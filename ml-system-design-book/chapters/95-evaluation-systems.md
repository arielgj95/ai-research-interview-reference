# Evaluation systems for frontier models

An evaluation reports that a model improved by two points. Before choosing the checkpoint, ask what was measured, which examples moved, and whether the same change would show up on another sample. A parser fix or a change in the grader can move the score even when the underlying answers have stayed the same.

An evaluation platform has to preserve enough information to tell these cases apart. We'll start with individual examples and graders, then work up to uncertainty, checkpoint selection and release decisions.

## What evaluation is for

Evaluation serves several consumers with different needs. **Researchers** need fast, sensitive signals to compare variants during development, which favours cheap automated metrics with low variance. **Release decisions** need trustworthy, comprehensive assessments of capability, behaviour and safety on held-out data, with uncertainty quantified. **Regression detection** needs stable suites run on every candidate to catch breakage. **Capability tracking** follows progress across model generations. **Safety assessment** needs adversarial and worst-case evaluation, not averages. **External reporting** needs reproducible, documented results. A single benchmark score serves none of these well; an evaluation system provides suites designed for each, with known noise levels and clear rules about which suites may influence training.

## The statistics of benchmark results

An accuracy measured on $n$ independent items with true accuracy $p$ has standard error $\sqrt{p(1-p)/n}$. On 1,000 items at 70% accuracy, the standard error is 1.4 points and a 95% confidence interval is about $\pm2.8$ points, so a single-model interval is too coarse to resolve many one- or two-point changes. It does not decide the significance of a paired difference; that depends on the discordant items. Small benchmarks of a few hundred items, common for hard tasks, have intervals of $\pm5$ points or more.

**Paired comparisons.** Run both models on the same evaluation items. For item $i$, let $a_i$ and $b_i$ be the two correctness indicators. The difference in measured accuracies is the mean of $d_i=a_i-b_i$. For independent items from a common population,

```math
\mathop{\mathrm{Var}}\nolimits (\hat p_A-\hat p_B)=\frac{\mathop{\mathrm{Var}}\nolimits (d_i)}{n}
=\frac{\mathop{\mathrm{Var}}\nolimits (a_i)+\mathop{\mathrm{Var}}\nolimits (b_i)-2\mathop{\mathrm{Cov}}\nolimits (a_i,b_i)}{n}.
```

Both models can fail on the same hard items, giving positive covariance and reducing the variance of their difference. High single-model uncertainty can therefore coexist with a precise comparison. A negative covariance would have the opposite effect. Use paired examples in a bootstrap, or use McNemar's test for binary correctness with independent paired items. Both methods keep the outcomes from one item together. The laboratory changes the per-item correlation and measures how it affects precision.

As a check, suppose both models are correct on 700 of 1,000 items. If their predictions are correct on exactly the same 700 items, every observed $d_i$ is zero. If each is correct on 100 items that the other misses, the means are still equal, but 200 differences are nonzero and the observed variance is larger. The two marginal accuracies alone cannot distinguish these two experiments.

**Clustered items** (several questions about one passage, several tests of one function, multiple turns of one conversation) are not independent, so the effective sample size is smaller than the item count; standard errors should be computed by clustering (resampling clusters in the bootstrap). **Stochastic generation** at non-zero temperature adds variance per item; evaluating each item several times and averaging reduces it, and the number of samples per item trades off against the number of items (more items usually reduce variance more). **Multiple comparisons** arise when a release compares two models on fifty benchmarks: at a 5% level, two or three "significant" differences are expected by chance, so the family of comparisons needs correction (Holm or Benjamini–Hochberg) or, better, pre-registered primary metrics. The **minimum detectable difference** of each suite, computed before running it, tells decision-makers which differences the suite can resolve.

## Instability and variance decomposition

A common and serious problem: a new model looks better on aggregate evaluations, but on one critical domain its results are unstable, excellent in some runs and catastrophic in others. The question is whether the instability comes from the model's stochasticity, from nondeterminism in the environment or harness, from the grader, or from differences between the artifacts evaluated (two "runs" that actually used different checkpoints, prompts or tool versions). The first rule is **do not estimate stochasticity from non-identical artifacts**: every run must record the exact model, inference configuration (sampling parameters, seeds, quantization, serving engine version), prompt template, harness version, tool and environment versions, and grader version, and comparisons must hold all but one fixed.

A **nested experiment** then decomposes variance. For each item, run the model several times with different seeds (model stochasticity), re-run the environment with the same model output where possible (environment nondeterminism: flaky tests, timing, network), and re-grade the same output several times (grader variance, for model-based graders). A random-effects analysis attributes the total variance to items, seeds, environment runs and grading; the laboratory performs one. Typical fixes follow the dominant component: more seeds and reporting distributions for model stochasticity; hermetic environments, pinned dependencies and retries for infrastructure flakiness (with failures classified as infrastructure rather than model errors); several grader samples, calibrated rubrics or deterministic graders for grader variance; and investigation of bimodal behaviour (a model that sometimes takes a wrong strategy early and never recovers) as a genuine model property worth reporting, not averaging away. For critical domains, the release criterion may be a worst-case or lower-percentile metric across runs rather than the mean.

## Variance components and how to spend an evaluation budget

The nested experiment above can be made quantitative, and the same model tells how to allocate a budget. Let the score of item $i$ under generation seed $s$ and grader sample $g$ be

```math
y_{isg}=\mu+a_i+b_{is}+c_{isg},
```

with independent zero-mean effects of variances $\sigma_a^2$ (item difficulty), $\sigma_b^2$ (generation stochasticity) and $\sigma_c^2$ (grader noise), in a balanced design with $n$ items, $r$ seeds per item and $m$ grades per output. For binary outcomes the model holds approximately for the item-level probabilities; for graded scores it holds as written. The three mean squares of the nested analysis of variance have expectations

```math
\mathbb E\thinspace\mathrm{MS}_C=\sigma_c^2,\qquad \mathbb E\thinspace\mathrm{MS}_B=\sigma_c^2+m\sigma_b^2,\qquad \mathbb E\thinspace\mathrm{MS}_A=\sigma_c^2+m\sigma_b^2+rm\sigma_a^2,
```

where $`\mathrm{MS}_C`$ is the mean square of grades around their output's mean, $`\mathrm{MS}_B`$ of output means around their item's mean, and $`\mathrm{MS}_A`$ of item means around the grand mean, each divided by its degrees of freedom. Subtracting adjacent expectations gives unbiased method-of-moments estimators: $`\hat\sigma_c^2=\mathrm{MS}_C`$, $`\hat\sigma_b^2=(\mathrm{MS}_B-\mathrm{MS}_C)/m`$, $`\hat\sigma_a^2=(\mathrm{MS}_A-\mathrm{MS}_B)/(rm)`$, truncated at zero when sampling noise makes a difference negative.

**Allocation.** The suite mean has variance $\big(\sigma_a^2+\sigma_b^2/r+\sigma_c^2/(rm)\big)/n$, and with costs $c_i$ per item (writing or preparing it, setting up its environment), $c_g$ per generation and $c_j$ per grade, a budget buys $n=B/(c_i+rc_g+rmc_j)$ items. The product of variance and cost per item is minimized, by the Cauchy–Schwarz inequality applied to $(\sum_k v_k)(\sum_k c_k)\ge(\sum_k\sqrt{v_kc_k})^2$, when each variance term is proportional to its cost term, which gives

```math
r^\ast=\sqrt{\frac{\sigma_b^2\thinspace c_i}{\sigma_a^2\thinspace c_g}},\qquad m^\ast=\sqrt{\frac{\sigma_c^2\thinspace c_g}{\sigma_b^2\thinspace c_j}},
```

rounded to integers of at least one. The classical advice "more items, not more samples per item" is the case $r^\ast<1$: cheap items and modest generation noise. It reverses for agentic tasks, whose items are expensive to build (an environment, a repository at a commit, a grader) and whose outcomes vary strongly between runs: there several runs per task are the efficient design, which is also what reliability metrics such as succeeding in all of $k$ runs require.

```python
import numpy as np

# Lab 95.A: variance components of an evaluation (items > seeds > grader samples) and the optimal allocation.
def r95a_sample(n, r, m, sd, rng):
    a = rng.normal(0, sd[0], (n, 1, 1)); b = rng.normal(0, sd[1], (n, r, 1)); c = rng.normal(0, sd[2], (n, r, m))
    return 0.6 + a + b + c

def r95a_components(y):
    """Method-of-moments (ANOVA) estimates from the expected mean squares of the nested design."""
    n, r, m = y.shape
    ms_c = ((y - y.mean(2, keepdims=True))**2).sum()/(n*r*(m - 1))
    ms_b = m*((y.mean(2) - y.mean((1, 2))[:, None])**2).sum()/(n*(r - 1))
    ms_a = r*m*((y.mean((1, 2)) - y.mean())**2).sum()/(n - 1)
    return np.sqrt(max(ms_a - ms_b, 0)/(r*m)), np.sqrt(max(ms_b - ms_c, 0)/m), np.sqrt(ms_c)

r95a_rng = np.random.default_rng(9501)
r95a_regimes = {   # name: (sd item, sd seed, sd grader), (cost item, cost generation, cost grade)
    'static benchmark': ((0.30, 0.15, 0.10), (1.0, 2.0, 0.5)),
    'agentic tasks': ((0.20, 0.30, 0.15), (40.0, 4.0, 1.0)),
}
for r95a_name, (r95a_sd, (r95a_ci, r95a_cg, r95a_cj)) in r95a_regimes.items():
    r95a_est = np.array([r95a_components(r95a_sample(400, 4, 3, r95a_sd, r95a_rng)) for _ in range(50)])
    r95a_r = np.sqrt(r95a_sd[1]**2*r95a_ci/(r95a_sd[0]**2*r95a_cg)); r95a_m = np.sqrt(r95a_sd[2]**2*r95a_cg/(r95a_sd[1]**2*r95a_cj))
    print(f"{r95a_name}: true sd {r95a_sd}, estimated ({r95a_est[:, 0].mean():.3f}, {r95a_est[:, 1].mean():.3f}, "
          f"{r95a_est[:, 2].mean():.3f}); optimal r* = {r95a_r:.2f}, m* = {r95a_m:.2f}")
    r95a_budget = 6000.0
    for r95a_rr in (1, 2, 5, 10):
        r95a_mm = 1
        r95a_n = int(r95a_budget/(r95a_ci + r95a_rr*(r95a_cg + r95a_mm*r95a_cj)))
        r95a_var = (r95a_sd[0]**2 + r95a_sd[1]**2/r95a_rr + r95a_sd[2]**2/(r95a_rr*r95a_mm))/r95a_n
        r95a_emp = np.std([r95a_sample(r95a_n, r95a_rr, r95a_mm, r95a_sd, r95a_rng).mean() for _ in range(300)])
        print(f"  r = {r95a_rr:2d}, m = 1: {r95a_n:4d} items, standard error {np.sqrt(r95a_var):.4f} (simulated {r95a_emp:.4f})")
```

The estimators recover the components (0.302, 0.150, 0.100 against 0.30, 0.15, 0.10). For the static benchmark the formula gives $r^\ast=0.35$, so one seed per item is optimal and a 6,000-unit budget gives a standard error of 0.0085 with 1,714 items, against 0.0201 when the same money buys ten seeds for 230 items. For agentic tasks $r^\ast=4.74$: five runs per task give 0.0261 (simulated 0.0270) against 0.0339 for one run on more tasks. The simulated standard errors agree with the formula within sampling error.

## Contamination and held-out evaluation

A model that saw a benchmark's test items during training reports inflated scores. Contamination enters through web crawls, synthetic data generated by models that saw the benchmark, and fine-tuning sets assembled from public sources. Defences operate on both sides. On the data side, **decontamination** removes training documents with long $n$-gram overlaps with evaluation items (Chapter 90). On the evaluation side, **private test sets** that never appear publicly, **canary strings** embedded in evaluation data so that their presence in training data can be detected, **dynamic benchmarks** with new items created after the model's training cut-off, and **perturbation tests** (rephrased or modified items, on which a contaminated model degrades more than a genuinely capable one) give independent evidence. A principle useful for release decisions: **the closer an evaluation is to training visibility, the less weight it deserves.** Evaluations used for hyperparameter tuning, checkpoint selection or as training rewards are optimized against and become optimistic; release decisions rely on suites the development process has not touched.

## Selection among checkpoints, and the reuse of a test set

"The closer an evaluation is to training visibility, the less weight it deserves" has two quantitative forms.

**Selection.** Choosing the best of $m$ checkpoints by their scores on one test set inflates the chosen score even if no checkpoint is better than another. If each observed score is the true accuracy plus noise with standard error $\sigma$, and the noises of different checkpoints have pairwise correlation $\rho$ (they share the test items, and similar checkpoints fail on similar items), write each noise as a shared part with variance $\rho\sigma^2$ plus an individual part with variance $(1-\rho)\sigma^2$. The shared part does not affect which checkpoint wins, so the optimism of the winner is

```math
\mathbb E[\text{observed best}]-\text{true}=\sqrt{1-\rho}\thinspace\sigma\thinspace\mathbb E\Big[\max_{j\le m}Z_j\Big]\le\sqrt{1-\rho}\thinspace\sigma\sqrt{2\ln m},
```

for independent standard normals $Z_j$. It grows slowly with $m$ but does not vanish, and correlation between checkpoints reduces it. When checkpoints truly differ, the same effect appears as the winner's curse of Chapter 68 and ML Chapter 11: the selected one is usually good but its score is optimistic. The remedy is structural: select on one set and report on another that played no part in the selection.

**Adaptive reuse.** A test set queried repeatedly, with each query chosen in light of earlier answers, can be overfitted even when no model ever sees its labels. The classical demonstration (Blum and Hardt, 2015) submits $k$ random classifiers on a test set of $n$ items with random labels, keeps those that score above chance, and submits their majority vote, whose reported accuracy exceeds chance by an amount of order $\sqrt{k/n}$ while its true accuracy is exactly one half. Leaderboards and internal suites used for hyperparameter tuning are subject to the same mechanism in a milder form. Dwork et al. (2015) showed that answering queries through a mechanism that adds noise or reveals only whether a holdout result differs from a training result (the reusable holdout) allows many adaptive queries with bounded overfitting, by a connection to differential privacy. In an evaluation platform the practical forms are a small number of decisions per protected set, coarse released results (pass or fail against a threshold), rotation of private sets, and a fresh confirmation set for the final claim.

**Laboratory.** Checkpoints of equal true accuracy 0.70 on 1,000 items, selected among 10 or 100 with error correlations 0 or 0.8, and the majority-vote attack on 4,000 random labels.

```python
# Lab 95.B: selecting the best of m checkpoints on one test set, and overfitting a reused test set.
r95b_rng = np.random.default_rng(9511)
R95B_N, R95B_P = 1000, 0.70                       # test items; every checkpoint has the same true accuracy

def r95b_select(m, rho, reps=4000):
    """m checkpoints whose per-item correctness agrees with correlation about rho; return optimism of the best."""
    se = np.sqrt(R95B_P*(1 - R95B_P)/R95B_N)
    common = r95b_rng.normal(0, se*np.sqrt(rho), (reps, 1))
    own = r95b_rng.normal(0, se*np.sqrt(1 - rho), (reps, m))
    observed_best = (R95B_P + common + own).max(axis=1)
    fresh = R95B_P + r95b_rng.normal(0, se, reps)          # the chosen checkpoint re-measured on a fresh set
    return observed_best.mean() - R95B_P, fresh.mean() - R95B_P, se

def r95b_expected_max(m):                         # E[max of m independent standard normals], by quadrature
    x = np.linspace(-8, 8, 20001); phi = np.exp(-x**2/2)/np.sqrt(2*np.pi)
    cdf = np.cumsum(phi)*(x[1] - x[0])
    return float(np.sum(x*m*phi*cdf**(m - 1))*(x[1] - x[0]))

for r95b_m in (10, 100):
    for r95b_rho in (0.0, 0.8):
        r95b_opt, r95b_fresh, r95b_se = r95b_select(r95b_m, r95b_rho)
        print(f"m = {r95b_m:3d}, error correlation {r95b_rho:.1f}: optimism {100*r95b_opt:4.2f} points "
              f"(sqrt(1-rho)*se*E[max] = {100*np.sqrt(1 - r95b_rho)*r95b_se*r95b_expected_max(r95b_m):4.2f}; "
              f"sqrt(2 ln m) bound {100*np.sqrt(1 - r95b_rho)*r95b_se*np.sqrt(2*np.log(r95b_m)):4.2f}); "
              f"fresh confirmation {100*r95b_fresh:+5.2f}")

# Adaptive reuse: k random classifiers queried on a test set with random labels; keep those scoring above
# chance and take their majority vote (the attack of Blum and Hardt). True accuracy of anything is 0.5.
R95B_TEST = 4000
r95b_y = r95b_rng.integers(0, 2, R95B_TEST)
for r95b_k in (100, 1000, 4000):
    r95b_preds = r95b_rng.integers(0, 2, (r95b_k, R95B_TEST))
    r95b_acc = (r95b_preds == r95b_y).mean(axis=1)
    r95b_keep = r95b_preds[r95b_acc > 0.5]
    r95b_vote = (r95b_keep.mean(axis=0) > 0.5).astype(int)
    print(f"k = {r95b_k:4d} queries: reported test accuracy of the vote {(r95b_vote == r95b_y).mean():.3f} "
          f"(true accuracy 0.500; sqrt(k/n) = {np.sqrt(r95b_k/R95B_TEST):.2f})")
```

With ten independent checkpoints of equal quality the winner looks 2.23 points better than it is, matching $\sigma\thinspace\mathbb E[\max]=2.23$; with a hundred, 3.63 points. Error correlation 0.8 reduces these to 1.01 and 1.63, as $\sqrt{1-\rho}$ predicts, and the $\sqrt{2\ln m}$ bound is loose by about a quarter at these $m$. Re-measuring the chosen checkpoint on a fresh set removes the optimism (within ±0.02 points). The adaptive attack reports 54.0%, 60.0% and 72.0% accuracy after 100, 1,000 and 4,000 queries on labels that no model can predict.

### Practice separating a parser regression from a model regression

One checkpoint answers a numerical task with the string 42 and another writes “The answer is 42.” The grading rule demands just an integer. If the task really requires that exact format, the longer answer fails the interface contract. If the task measures numerical correctness, both answers should pass a rubric that extracts the final integer. That extraction must reject malformed or ambiguous responses, such as an answer with two conflicting final values.

Save the outputs and evaluate them with both grader versions before rerunning generation. If the score changes when only the parser changes, the original comparison mixed evaluation changes with model changes. Keep the two measurements separate: correctness of the answer and compliance with the output format. When comparability across releases matters, run a fixed set of anchor cases through both graders and record which decisions changed.

## Graders

**Exact-match and programmatic graders** (string match after normalization, numeric tolerance checks, unit tests, schema validation, environment success conditions) are cheap, deterministic and hard to game when well designed, and should be used wherever correctness is checkable. Their failure modes are brittleness (a correct answer in an unexpected format marked wrong) and exploits (Chapter 91).

**Model-graded evaluation** uses a language model with a rubric to score open-ended outputs: helpfulness, correctness against a reference, groundedness in sources, adherence to instructions, policy compliance. It scales to tasks without programmatic checks, and it has known biases: position bias in pairwise comparisons, preference for longer and more confident answers, preference for outputs resembling the grader's own style, and sensitivity to rubric wording. Model graders are therefore **calibrated** against human judgments on a sample (agreement rates, confusion matrices by category), **debiased** (swapping positions, controlling length), **versioned** (a grader update is a change to the measurement and needs re-baselining), and **monitored** for drift. Using the same model family as both the evaluated model and the grader invites self-preference.

**Human evaluation** remains the reference for subjective quality and safety: pairwise preference judgments by trained raters with guidelines, measured agreement, and adjudication; expert evaluation for specialized domains (medicine, law, code security). Pairwise judgments across many models are aggregated into ratings with the **Bradley–Terry** model, $P(i\succ j)=\sigma(\theta_i-\theta_j)$, fitted by maximum likelihood (Elo ratings are an online approximation), with bootstrap confidence intervals; public arenas aggregate crowd judgments this way, with the caveat that crowd preferences reward style and that prompt distributions in arenas differ from any given product's.

### Estimate grading error from a stratified audit

An automatic grader accepts 900 of 1,000 answers and rejects 100. You can manually audit 100 answers. You sample 50 accepted and 50 rejected answers uniformly within their respective groups. A manual reviewer finds 5 wrong decisions among the accepted answers and 15 among the rejected answers. How often does the grader disagree with the manual reviewer on the original population?

The audit deliberately samples rejected answers at a much higher rate. Taking $`(5+15)/100=20\%`$ describes the selected audit mix. For the original 1,000, estimate error within each group. The estimates are $`5/50=10\%`$ in the accepted group and $`15/50=30\%`$ in the rejected group. The original weights are $900/1000=0.9$ and $100/1000=0.1$. The weighted estimate is $0.9(0.10)+0.1(0.30)=0.12$, or 12%.

You can also estimate how many answers the reviewer would accept. About $900(45/50)=810$ of the automatic acceptances are correct, and about $100(15/50)=30$ rejected answers should have passed. That gives $`(810+30)/1000=84\%`$. State the sampling uncertainty before comparing nearby checkpoints. If answers share task templates or repeated prompts, draw or resample at a unit that reflects this dependence. Use a written rubric and check reviewer agreement so the manual judgments have a consistent meaning.

```python
from fractions import Fraction

weights = [Fraction(9, 10), Fraction(1, 10)]
error_rates = [Fraction(5, 50), Fraction(15, 50)]
assert sum(weight * rate for weight, rate in zip(weights, error_rates)) == Fraction(12, 100)
assert Fraction(900 * 45 + 100 * 15, 50 * 1000) == Fraction(84, 100)
```

## The architecture of an evaluation platform

A research organization may produce thousands of checkpoints per month, each to be evaluated on hundreds of tasks with thousands of items: on the order of $10^{10}$ model evaluations and $10^{13}$ generated tokens per month (Chapter 69). Manual scripts cannot handle this; an **evaluation platform** does (Figure 95.1).

![Figure 95.1. An evaluation platform. Versioned suites (data, prompts, harness, graders) are scheduled against checkpoints with priorities and caching; generation runs on the inference platform and agentic tasks in sandboxes; grading and statistical comparison produce results stored with full lineage.](../diagrams/sd-eval-platform.pdf)

**Suite registry.** Each evaluation suite is a versioned artifact: the dataset (with access controls for private sets), the prompt templates and few-shot examples, the harness code (how outputs are parsed, how multi-turn or agentic interactions proceed), the graders and their versions, the metrics, and documentation of what the suite measures and its noise level. Changing any component creates a new version, and results are comparable only within a version.

**Scheduling.** Checkpoints are registered as they are produced; policies decide which suites run on which checkpoints (a cheap core suite on every checkpoint, the full suite on candidates), with priorities (release candidates first, then active experiments) and quotas per team. **Caching** keyed by (checkpoint, suite version, inference configuration) avoids recomputing results; **deduplication** avoids evaluating identical checkpoints twice. **Execution** uses the inference platform's batch interface for generation (Chapter 89), which fills idle capacity, and a sandbox fleet for agentic tasks (Chapter 92), with retries for infrastructure failures that are recorded as such.

**Results and analysis.** Results are stored per item (not only aggregates), with outputs, grades and all versions, so that comparisons can be paired, slices computed after the fact, and failures inspected. A **comparison service** computes paired differences with confidence intervals, corrects for multiple comparisons, and flags regressions beyond the minimum detectable difference. Dashboards show capability trends across checkpoints. Access controls protect private test sets and outputs on sensitive evaluations.

**Reproducibility.** Every result can be regenerated from its recorded versions, and the platform periodically re-runs reference checkpoints to detect harness or infrastructure drift (a change in results for an unchanged model indicates a measurement problem).

## Behavioural evaluation and auditing

Beyond capabilities, frontier models are evaluated for behaviours: honesty (admitting uncertainty, not fabricating), sycophancy (changing answers to agree with users), instruction-hierarchy compliance, refusal behaviour (harmful compliance and over-refusal), consistency of values across contexts, and, for agents, behaviour in long autonomous tasks (respecting permissions, not taking unrequested actions). These are probed with targeted suites, with **automated red-teaming** in which attacker models generate prompts designed to elicit undesired behaviour, and with **audits** that sample model outputs at scale and search for problems. Rare behaviours require many samples or targeted search: if a behaviour occurs once in $10^5$ conversations, finding it needs millions of samples or methods that steer sampling toward risky regions (importance sampling, adversarial prompt generation), and estimating its rate needs the statistics of rare events (Chapter 94). Interpretability tools that inspect internal representations can complement behavioural tests by searching for features associated with deception or with specific concepts (Chapter 59), and research infrastructure for such audits runs large numbers of instrumented forward passes, a workload of its own.

## Safety and dangerous-capability evaluation

Safety evaluation asks whether a model could cause or enable serious harm: providing meaningful assistance with biological, chemical, nuclear or radiological weapons; conducting cyberattacks; manipulating or deceiving at scale; or acting autonomously in ways that evade oversight. These **dangerous-capability evaluations** differ from benchmarks in two ways. They must measure what the model can do with **serious elicitation effort** (fine-tuning, tools, scaffolding, many attempts), since a determined adversary would use them, not what it does with a default prompt; and they are compared against **thresholds** defined in advance in a developer's safety policy, with predefined mitigations if thresholds are crossed. **Uplift studies** compare what people can do with and without the model. Results feed release decisions and the safeguards applied at deployment (Chapter 97). These evaluations are conducted with access controls, since the evaluation data itself can be hazardous.

## Online evaluation and model routing

Offline evaluation predicts; online evaluation measures. Deployed models are compared with **A/B tests** on product metrics (task success, user ratings, retention, cost) with the usual design concerns (Chapter 96): randomization by user, sufficient duration, guardrails on safety signals and latency. Conversational products can collect **pairwise preferences** directly by occasionally showing two responses and asking users to choose, which is an online analogue of interleaving. **Shadow scoring** runs a candidate model on production prompts without showing its outputs, grading them offline for quality and safety on the real distribution.

**Model routing** systems choose among several models per request (Chapter 88), and their evaluation must account for the router: the quality of the routed system depends on the router's decisions, so evaluation measures system-level quality and cost, the router's accuracy at predicting which model is needed, and the quality on requests routed to each model. Changing a model changes the router's optimal policy, so router and models are evaluated together.

## The release decision

Consider the case of two candidate models, where model B wins most benchmarks and human preference tests but is more expensive, more verbose, behaves differently with tools, and has several rare safety regressions. The decision is not binary. Options include **rejecting** B, **fixing and re-evaluating** (targeted post-training on the regressions, verbosity control), a **restricted release** (to some users, surfaces or use cases where the regressions do not matter), a **routed release** (B for request types where it is clearly better, A elsewhere), and a **global release**. The analysis weighs each dimension separately rather than averaging: capability gains measured on held-out suites with confidence intervals; cost per successful task rather than per token (verbosity raises cost and may lower user satisfaction); tool-behaviour changes that may break integrations (evaluated with customers' workflows); and safety regressions judged by severity and by whether system-level safeguards contain them (Chapter 97), not by their average rate. Gains on evaluations close to training (tuned benchmarks) carry less weight than gains on untouched suites and online tests. The decision and its evidence are documented.

## Release gates as hypothesis tests

A release gate with many criteria is a family of tests, and its error rates depend on how they are combined. Two structures arise and need opposite treatment.

**"Every metric must pass" is an intersection–union test.** Let the candidate pass metric $k$ if its difference from the baseline is shown to be no worse than a margin $\delta_k$, a non-inferiority test of $H_{0k}:\Delta_k\le-\delta_k$ against $H_{1k}:\Delta_k>-\delta_k$ at level $\alpha$, typically by requiring the lower confidence bound of $\Delta_k$ to exceed $-\delta_k$. Release requires rejecting every $H_{0k}$. The error to control is a false release: releasing when at least one metric is in fact worse than its margin. If metric $k^\ast$ is such a metric, a release requires in particular that its test wrongly rejects, which happens with probability at most $\alpha$; hence

```math
P(\text{false release})\le\alpha
```

with no multiplicity correction (Berger, 1982). Correcting each test to $\alpha/K$ only makes good candidates fail. The price of the structure is power: a candidate equal to the baseline on $K$ independent metrics passes with probability $\prod_k(1-\beta_k)$, so twenty metrics each passed with probability 0.99 are all passed with probability 0.82. Margins and sample sizes must therefore be set so that per-metric power is very high, and metrics that measure the same thing should be merged rather than gated separately.

**"Alarm if any metric regressed" is a union test.** A monitoring or canary alarm that fires if any of $K$ metrics shows a significant regression, when none has regressed, fires with probability $1-(1-\alpha)^K$ for independent metrics, 64% for twenty metrics at 5%. Here the family-wise error must be controlled, with Holm's step-down procedure or, when many alarms are acceptable and their share must be bounded, Benjamini–Hochberg (Chapter 77 treats sequential alarms).

The two combine in a release decision: a primary metric tested for superiority, guardrails tested for non-inferiority as an intersection–union family, safety criteria as hard thresholds on worst-case or lower-percentile results, and a separately corrected exploratory family whose findings prompt investigation but do not gate.

**Laboratory.** Twenty metrics, each difference measured with standard error 0.25 points and gated at a margin of one point.

```python
from scipy import stats
# Lab 95.C: release gates. "Every metric non-inferior" (intersection-union) versus "alarm on any regression" (union).
r95c_rng = np.random.default_rng(9521)
R95C_K, R95C_SE, R95C_MARGIN, R95C_ALPHA = 20, 0.25, 1.0, 0.05     # metrics, standard error of each difference, margin (points)
R95C_Z = stats.norm.ppf(1 - R95C_ALPHA)

def r95c_gate(true_diff, alpha_each, reps=200_000):
    est = true_diff + r95c_rng.normal(0, R95C_SE, (reps, R95C_K))
    passes = (est - stats.norm.ppf(1 - alpha_each)*R95C_SE) > -R95C_MARGIN   # lower bound above -margin
    return passes.all(axis=1).mean()

r95c_equal = np.zeros(R95C_K)
r95c_bad = np.zeros(R95C_K); r95c_bad[3] = -R95C_MARGIN                 # one metric exactly at the margin (a true null)
print(f"candidate equal on all 20 metrics: P(release) {r95c_gate(r95c_equal, R95C_ALPHA):.3f} at alpha 0.05 per test, "
      f"{r95c_gate(r95c_equal, R95C_ALPHA/R95C_K):.3f} with Bonferroni")
print(f"one metric worse by the margin: P(false release) {r95c_gate(r95c_bad, R95C_ALPHA):.4f} (bound {R95C_ALPHA})")
r95c_bad5 = np.zeros(R95C_K); r95c_bad5[:5] = -R95C_MARGIN
print(f"five metrics worse by the margin: P(false release) {r95c_gate(r95c_bad5, R95C_ALPHA):.6f}")

# Monitoring alarm: flag a regression on any metric (one-sided test of difference < 0), no true regression anywhere.
r95c_est = r95c_rng.normal(0, R95C_SE, (200_000, R95C_K))
r95c_p = stats.norm.cdf(r95c_est/R95C_SE)                              # small when the estimate is very negative
r95c_raw = (r95c_p < R95C_ALPHA).any(axis=1).mean()
r95c_sorted = np.sort(r95c_p, axis=1)
r95c_holm = (r95c_sorted < R95C_ALPHA/(R95C_K - np.arange(R95C_K))).cumprod(axis=1).any(axis=1).mean()
print(f"alarm on any of 20 metrics with no regression: uncorrected {r95c_raw:.3f}, Holm {r95c_holm:.3f}")
```

A candidate equal to the baseline on all twenty metrics passes the uncorrected gate with probability 0.830 and the Bonferroni-corrected gate with probability 0.083, so correcting an intersection–union gate mostly blocks good releases. When one metric is exactly at its margin, the uncorrected gate releases with probability 0.0420, within the bound of 0.05, and with five such metrics essentially never. For alarms the conclusion reverses: twenty uncorrected tests raise a false alarm 64.3% of the time with no regression anywhere, and Holm's procedure brings this to 4.8%.

## Estimating the rate of rare behaviours

Behavioural audits estimate rates of events that may occur once in tens of thousands of conversations. The statistics are those of Chapter 94's rare failures. With no occurrences in $n$ independent samples, the one-sided 95% upper bound on the rate is about $3/n$; with $k$ occurrences, the exact Poisson or binomial interval applies. Targeted search (adversarial prompt generation, importance sampling toward risky contexts) finds rare behaviours far faster than uniform sampling, but its hit rate is not the deployment rate: converting it requires the sampling weights, as in Horvitz–Thompson estimation, and the weights require that the targeted distribution covers the deployment distribution. Jones et al. (2025) fit the tail of the distribution of per-query elicitation probabilities to forecast how often a behaviour appears at deployment scale from a much smaller evaluation, which is an extrapolation whose error must itself be validated on behaviours with known rates.

## Research state, 2024–2026

The statistics of evaluation received sustained attention, read here at the level of abstracts: Miller (2024) on error bars, clustering and paired analysis for language-model evaluations; Heineman et al. (2025) on the signal-to-noise ratio of benchmarks across training and how to choose and smooth evaluations so that small-scale decisions predict large-scale results; Chiang et al. (2024) on the Chatbot Arena's Bradley–Terry ratings and their confidence intervals, with later critiques of selective submission discussed in ML Chapter 37; prediction-powered inference (Angelopoulos et al., 2023) for combining many model-judge labels with few human labels (SD Chapter 151); Jones et al. (2025) on forecasting rare behaviours; and the classical work on adaptive data analysis (Dwork et al., 2015; Blum and Hardt, 2015) that explains why repeatedly used test sets become optimistic. Open problems are evaluation of agents whose environments change, measurement of capabilities for which no reliable grader exists, and release decisions that combine many correlated metrics without either ignoring multiplicity or destroying power.

## Worked design: an evaluation platform for thousands of checkpoints

*Requirements.* Evaluate 10,000 checkpoints per month across research teams on suites of up to 200 tasks; give each team results within hours for core suites; provide release-quality evaluation with statistical comparisons; protect private and hazardous evaluation data; make every result reproducible.

*Design.* A suite registry with versioned datasets, harnesses and graders; a scheduler with tiers (core suite on every checkpoint, full suite on candidates, safety and dangerous-capability suites on release candidates under restricted access), priorities and quotas; a result cache keyed by checkpoint hash, suite version and inference configuration; generation through the inference platform's batch interface during off-peak hours and on reserved capacity for release candidates; agentic tasks in a sandbox fleet with hermetic, pinned environments; graders as services (programmatic, model-based with calibration records, human evaluation queues for pairwise studies); per-item result storage with lineage; a comparison service producing paired confidence intervals, multiple-comparison corrections and regression alerts; periodic re-runs of reference checkpoints to detect measurement drift.

*Capacity.* At $2\times10^{10}$ evaluations and $10^{13}$ generated tokens per month, generation is the dominant cost, a substantial share of an inference fleet; caching, tiering (most checkpoints get only the core suite), and sampling items for intermediate checkpoints keep it within budget.

### Practice with different tests for screening and release

A team produces 30 checkpoints. A screening suite costs 100 units per checkpoint and a held-out release suite costs 2,000. With a budget of 9,000 units, screen all 30 for 3,000 and reserve 6,000 for three release evaluations. Set the advancement rule before viewing the held-out results. If the team later uses those results to choose new checkpoints or revise its policy, treat that suite as development evidence for those later iterations. Keep a separate confirmation set for the selected release decision.

Suppose 40 tasks come from the same five templates with only names changed. Compare candidates on the same tasks, but account for dependence across tasks built from one template. Resampling paired outcomes one task at a time may produce an artificially narrow interval. Sample whole template families when those are the independent sampling units, and report how many you actually observed. Five families can support a useful diagnostic even when they give too little evidence for a precise release claim.

## Worked design: diagnosing an unstable critical domain

*Situation.* A new model improves aggregate scores, but on a medical question-answering domain some evaluation runs show excellent results and others catastrophic ones.

*Procedure.* First verify that the runs used identical artifacts (checkpoint hash, inference configuration, harness, grader versions); differences there explain many apparent instabilities. Then run a nested experiment: each item with several seeds, each output graded several times, environment re-runs where applicable. Decompose variance: if seeds dominate, model stochasticity is a major source of variability. Inspect repeated conditional outcomes separately before claiming bimodality; variance alone cannot establish distribution shape. A wrong early strategy or intermittent tool call is a hypothesis to test, not a consequence of a large variance component; if grading dominates, the rubric or grader is unreliable for this domain and needs calibration against expert judgments; if environment runs dominate, the harness is flaky. Report the distribution across seeds, not just the mean, and gate release on a low percentile for this domain. Add the failure strategies to targeted training and to the suite.

## Implementation laboratory

The laboratory compares paired and unpaired standard errors, decomposes evaluation variance, demonstrates multiple-comparison corrections, and fits Bradley–Terry ratings.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(27)

# 1. Paired vs unpaired comparison on the same 1,000 items. Item difficulty is shared by the models;
# the wider its spread, the more correlated their per-item results and the more pairing helps.
n = 1_000
for spread in [1.5, 3.0, 5.0]:
    difficulty = rng.normal(0, spread, n)
    a = rng.random(n) < 1 / (1 + np.exp(difficulty - 0.9))
    b = rng.random(n) < 1 / (1 + np.exp(difficulty - 1.0))
    se_unpaired = np.sqrt(a.mean() * (1 - a.mean()) / n + b.mean() * (1 - b.mean()) / n)
    se_paired = np.std(b.astype(int) - a.astype(int), ddof=1) / np.sqrt(n)
    print(f"difficulty spread {spread}: per-item correlation {np.corrcoef(a, b)[0, 1]:.2f}, "
          f"SE of difference unpaired {se_unpaired:.4f}, paired {se_paired:.4f} (ratio {se_unpaired / se_paired:.2f})")
disc_ab, disc_ba = np.sum(a & ~b), np.sum(~a & b)
p_mcnemar = stats.binomtest(min(disc_ab, disc_ba), disc_ab + disc_ba, 0.5).pvalue
print(f"McNemar: A-only correct {disc_ab}, B-only correct {disc_ba}, p = {p_mcnemar:.3f}")
p = 0.7
for size in [200, 1_000, 5_000]:
    print(f"benchmark of {size:5d} items at 70%: 95% CI half-width {1.96 * np.sqrt(p * (1 - p) / size):.3f}")
```

```python
# 2. Gaussian random-effects demonstration: a continuous score, not restricted to [0, 1].
items, seeds, grades = 300, 8, 3
item_eff = rng.normal(0, 0.20, items)
seed_eff = rng.normal(0, 0.15, (items, seeds))                 # model stochasticity
grade_noise = rng.normal(0, 0.10, (items, seeds, grades))      # grader variance
y = 0.6 + item_eff[:, None, None] + seed_eff[:, :, None] + grade_noise
# method-of-moments estimates from nested means
grand = y.mean()
ms_grade = np.var(y - y.mean(axis=2, keepdims=True), ddof=0) * grades / (grades - 1)
seed_means = y.mean(axis=2)
ms_seed = np.var(seed_means - seed_means.mean(axis=1, keepdims=True), ddof=0) * seeds / (seeds - 1)
var_seed = ms_seed - ms_grade / grades
var_item = np.var(seed_means.mean(axis=1), ddof=1) - var_seed / seeds - ms_grade / (seeds * grades)
print(f"estimated SD: item {np.sqrt(max(var_item, 0)):.3f} (true 0.20), seed {np.sqrt(max(var_seed, 0)):.3f} (true 0.15), "
      f"grader {np.sqrt(ms_grade):.3f} (true 0.10)")
```

```python
# 3. Holm step-down controls family-wise error; BH is a different step-up rule.
def holm_rejections(values, alpha=.05):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be a finite vector in [0, 1]")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    order = np.argsort(values, kind="stable")
    rejected = np.zeros(len(values), dtype=bool)
    for rank, index in enumerate(order):
        if values[index] > alpha/(len(values)-rank):
            break  # Later larger thresholds do not permit resuming after failure.
        rejected[index] = True
    return rejected

assert not holm_rejections([.026, .027]).any()
assert holm_rejections([.001, .03]).all()
assert np.array_equal(holm_rejections([.03, .001, .9]), [False, True, False])
assert holm_rejections([]).size == 0

# Independent finite oracle: closed testing with every intersection's Bonferroni test.
# Reject H_i iff every intersection containing it is rejected. Exponential, small m only.
def closed_bonferroni(values, alpha=.05):
    values = np.asarray(values)
    rejected = np.ones(len(values), dtype=bool)
    for mask in range(1, 1 << len(values)):
        members = [i for i in range(len(values)) if mask >> i & 1]
        if np.min(values[members]) > alpha/len(members):
            rejected[members] = False
    return rejected

holm_rng = np.random.default_rng(9505)
for count in range(1, 7):
    for _ in range(40):
        values = holm_rng.choice([0., .001, .01, .02, .025, .026, .027, .03, .05, 1.], count)
        assert np.array_equal(holm_rejections(values), closed_bonferroni(values))

# Global-null demonstration: every rejection is a false discovery, so FDR = FWER
# for this special configuration. BH does not generally control FWER with true effects.
false_raw, false_holm, false_bh = 0, 0, 0
for _ in range(200):
    pvals = []
    for _ in range(50):
        x = rng.random(500) < 0.6; z = rng.random(500) < 0.6
        pvals.append(stats.ttest_ind(x, z).pvalue)
    pvals = np.asarray(pvals)
    false_raw += np.sum(pvals < 0.05)
    false_holm += holm_rejections(pvals).any()
    ordered = np.sort(pvals)
    false_bh += np.any(ordered <= 0.05*np.arange(1, 51)/50)
print(f"mean false findings without correction: {false_raw/200:.2f}; "
      f"global-null share of releases with any false finding: "
      f"Holm {false_holm/200:.2f}, BH {false_bh/200:.2f}")
```

```python
# 4. Bradley-Terry ratings from pairwise human preferences, with bootstrap intervals.
true_theta = np.array([0.0, 0.3, 0.5, 1.0])
pairs = [(i, j) for i in range(4) for j in range(4) if i < j]
data = []
for i, j in pairs:
    for _ in range(300):
        data.append((i, j, rng.random() < 1 / (1 + np.exp(-(true_theta[i] - true_theta[j])))))
data = np.array(data)
def fit(d, iters=500, lr=0.5):
    th = np.zeros(4)
    for _ in range(iters):
        i, j, y = d[:, 0].astype(int), d[:, 1].astype(int), d[:, 2]
        p = 1 / (1 + np.exp(-(th[i] - th[j]))); g = np.zeros(4)
        np.add.at(g, i, y - p); np.add.at(g, j, -(y - p))
        th += lr * g / len(d) * 4; th -= th[0]
    return th
est = fit(data)
boot = np.array([fit(data[rng.integers(0, len(data), len(data))], iters=200) for _ in range(100)])
for m in range(4):
    lo, hi = np.percentile(boot[:, m], [2.5, 97.5])
    print(f"model {m}: rating {est[m]:+.2f} (true {true_theta[m]:+.2f}), 95% CI [{lo:+.2f}, {hi:+.2f}]")
```

In these positively correlated fixtures, pairing has the smaller standard error. With negative correlation it can have a larger standard error than an unpaired calculation, but the paired analysis still matches the actual experimental design. The discordant outcomes determine whether a small percentage-point difference is statistically distinguishable; a single-model interval cannot settle that question. The variance decomposition recovers the item, seed and grader components, which tells an evaluator where to spend effort (more items, more seeds, or better grading). Comparing identical models on fifty benchmarks produces two to three "significant" differences per release without correction, and the simulation compares global-null error frequencies after correction. Holm controls family-wise error with valid marginal p-values, without requiring independence. The usual Benjamini–Hochberg guarantee is false-discovery-rate control under its independence or appropriate positive-dependence assumptions; it is not general family-wise control. Under the complete null only, every discovery is false, so FDR equals the probability of any rejection. The Bradley–Terry fit recovers the ratings with intervals that show which models are distinguishable.

## Interview questions with model answers

**"Model B beats model A by 1.5 points on a 1,000-item benchmark. Is B better?"** The aggregate percentages alone are insufficient. Inspect the paired per-item outcomes, discordances, clustering and generation seeds; then compute an interval or test for the actual contrast. A single accuracy interval cannot accept or reject this paired claim. Also account for multiple comparisons, selection and contamination.

**"How do you evaluate open-ended answers at scale?"** Model graders with rubrics, calibrated against human judgments on a sample, debiased for position and length, versioned and monitored; human pairwise evaluations for release-level decisions.

**"How do you know a benchmark result is not contamination?"** Decontamination of training data, canary strings, private and newly created test sets, perturbation tests, and comparing gains on clean versus potentially contaminated subsets.

**"Why store per-item results instead of aggregate scores?"** Paired comparisons, slicing, clustering corrections, failure analysis and re-grading all need item-level outputs and grades.

**"How do you evaluate a model routing system?"** At the system level (quality and cost of routed traffic), plus router accuracy and per-model quality on routed traffic; router and models change together.

## Hard interview questions with worked answers

**Q1 (release). "Model B wins benchmarks and human preference but is 30% more expensive, more verbose, changes tool-calling behaviour, and has three rare safety regressions. Decide."** Separate the dimensions. Verify the wins on held-out suites with paired intervals and online preference tests; compute cost per successful task (verbosity may erase the gain); test tool-calling changes against customers' integrations; assess each safety regression by severity and by whether deployed safeguards contain it. Likely decision: fix verbosity and the regressions with targeted post-training and re-evaluate; meanwhile, a routed or restricted release for request types where B is clearly better and the regressions are irrelevant, with monitoring; global release only when safety gates pass. Document the evidence.

**Q2 (evaluation drift). "The same reference checkpoint scored 2 points lower this week than last. Nothing changed in the model."** Something in the measurement changed: harness or prompt template version, inference engine or kernel (numerical differences, quantization), sampling parameters, grader model version, dataset version, or infrastructure failures counted as model errors. The reference re-run exists to catch exactly this; diff all recorded versions, re-run with last week's versions to confirm, and re-baseline affected comparisons.

**Q3 (graders). "A model-based grader rates the new model 8% higher, but human raters see no difference. Explain."** The grader prefers stylistic features the new model produces (length, formatting, confidence, similarity to the grader's own style) rather than quality. Check agreement with humans on this comparison specifically, control length, swap positions, use a different grader family, and rely on human evaluation for the decision; record the case in the grader's calibration set.

**Q4 (allocation). "We can afford 6,000 units of evaluation compute for an agentic suite. More tasks, or more runs per task?"** Estimate the variance components from a pilot (items, runs, grader samples) by the nested analysis of variance, then allocate by $r^\ast=\sqrt{\sigma_b^2c_i/(\sigma_a^2c_g)}$ runs per task and $m^\ast=\sqrt{\sigma_c^2c_g/(\sigma_b^2c_j)}$ grades per run. For static benchmarks with cheap items $r^\ast<1$ and one run on more items wins; for agentic tasks with expensive environments and noisy runs, several runs per task are optimal (about five in the laboratory, standard error 0.026 against 0.034 for one run).

**Q5 (selection). "We picked the best of 50 checkpoints on our main suite and it beats production by 2 points. Ship?"** Part of the 2 points is selection: the winner's expected optimism is $\sqrt{1-\rho}\thinspace\sigma\thinspace\mathbb E[\max_{j\le50}Z_j]$, about 1.5 points for independent noise with a standard error of 0.67 points, less if the checkpoints' errors are correlated. Re-measure the chosen checkpoint on a confirmation set that played no part in selection, and treat suites used repeatedly for tuning as optimistic in proportion to how often they were consulted.

**Q6 (gates). "The release gate has 20 guardrail metrics. Should we Bonferroni-correct it?"** No, if release requires every metric to pass a non-inferiority test: that is an intersection–union test, and a false release requires the specific violated metric's test to err, so the false-release rate is at most $\alpha$ without correction; correcting cut the probability of releasing a good candidate from 0.83 to 0.08 in the laboratory. Do correct alarms that fire if any metric regresses: twenty uncorrected tests at 5% fire 64% of the time with nothing wrong. Make per-metric power high by choosing margins and sample sizes, and merge redundant metrics.

## Exercises

**Exercise 95.1.** How many items are needed for a 95% confidence interval of $\pm1$ point on an accuracy near 50%?

*Solution.* $1.96\sqrt{0.25/n}=0.01$ gives $n\approx9{,}600$.

**Exercise 95.2.** Two models disagree on 80 items of a benchmark: A alone is correct on 30, B alone on 50. Is B significantly better (two-sided, 5%)?

*Solution.* Under the null, the 80 discordant items split 50/50; observing 30 or fewer for A has a two-sided binomial p-value of about 0.03, so yes at 5%.

**Exercise 95.3.** A benchmark has 100 passages with 10 questions each. Why is the effective sample size less than 1,000?

*Solution.* Questions about the same passage are correlated (a model that misreads the passage fails several), so the information is closer to that of a number of independent items between 100 and 1,000, depending on the intra-cluster correlation; bootstrap by passage.

**Exercise 95.4.** With 30 independent comparisons of identical models at a 5% level, what is the probability of at least one false positive?

*Solution.* $1-0.95^{30}\approx0.79$.

**Exercise 95.7.** In a nested design with $n=200$ items, $r=3$ seeds and $m=2$ grades, the mean squares are $`\mathrm{MS}_A=0.95`$, $`\mathrm{MS}_B=0.11`$ and $`\mathrm{MS}_C=0.03`$. Estimate the three variance components.

*Solution.* $\hat\sigma_c^2=0.03$, $\hat\sigma_b^2=(0.11-0.03)/2=0.04$, $\hat\sigma_a^2=(0.95-0.11)/6=0.14$.

**Exercise 95.8.** Twenty checkpoints have independent test noise with standard error 1 point and equal true quality. Estimate the optimism of the best one, given $\mathbb E[\max_{j\le20}Z_j]\approx1.87$.

*Solution.* About 1.9 points; the bound $\sqrt{2\ln20}\approx2.45$ overstates it.

**Exercise 95.9.** A gate has ten independent non-inferiority tests, each passed by a good candidate with probability 0.97. What is the probability of release, and what per-test power gives 0.9?

*Solution.* $0.97^{10}\approx0.74$; $0.9^{1/10}\approx0.9895$ per test.

## Two statistical traps in release gates

Holm is a *step-down* procedure. Sort m p-values and compare the smallest with α/m, then the next with α/(m−1), continuing only while every preceding test passed. With p-values .026 and .027 at α = .05, the first comparison fails against .025, so neither hypothesis is rejected. Testing each rank independently would incorrectly reject the second at .05. The laboratory checks the implementation against an independent exponential closed-testing construction on small families, rather than another copy of the same loop.

Pairing can also overturn a casual “the difference is smaller than one model's error bar” argument. On 1,000 common items, suppose A alone succeeds on 30 and B alone on 50. B gains two points, and the exact two-sided conditional binomial test on 80 discordances has p approximately .033. On a different benchmark with ten discordances, all favoring B, a one-point gain has two-sided p = 2/1024 ≈ .001953. Neither result establishes practical importance, transport to a new population, or permission to ignore a release gate; both show why the correct contrast matters.

**Exercise 95.5.** Three sorted p-values are .001, .03 and .9. Apply Holm at .05. **Solution.** Reject the first because .001 ≤ .05/3. Stop at the second because .03 > .05/2. The rejection set contains only the first; the last threshold is never reached. Changing the input order must not change the set of rejected hypotheses.

**Exercise 95.6.** A product tests twenty metrics, two of which have real improvements. Does a Benjamini–Hochberg FDR guarantee at .05 imply at most a 5% probability of any false launch claim? **Solution.** No. FDR controls the expected fraction of false discoveries among discoveries, with zero for an empty discovery set, under the procedure's dependence assumptions. Family-wise error controls the probability of at least one false rejection. They coincide under the complete null, but not in this mixed family. Choose the error criterion to match the release decision and define hard gates separately.

## Worked release: reject, hold and compare eligible candidates

Five checkpoints can all be “best” under different metrics. Make the decision in stages, with the protected outcomes, noninferiority margins and comparison family specified before inspecting winners. Suppose tool-task success may regress by at most one percentage point from the current production baseline; its difference margin is −1 point. The p99 TTFT limit is 1.2 seconds on a specified workload and failure configuration. For this exercise the latency entries are treated as validated upper bounds, and all unspecified hard gates are assumed to pass. A real decision needs sampling uncertainty for the tail and workload/failure coverage, not just a point p99 from a short run.

Define product utility before evaluation, for example a fixed 0–100 index combining 70% verified task completion with 30% independently adjudicated helpfulness on a fixed task mixture. Such weights are product assumptions to defend, not a universal quality metric. Use appropriate paired, clustered or simultaneous intervals for the predeclared family.

| Candidate | Tool-success difference interval | Utility change | Cost ratio | TTFT bound | First decision |
|---|---|---:|---:|---:|---|
| A | [−5, −3] points | +6 | 1.2 | 1.0 s | Reject universal replacement |
| B | [−2, +0.5] points | +5 | 1.1 | 1.0 s | Hold for unresolved protected regression |
| C | [−0.4, +0.8] points | +3 | 1.15 | 1.1 s | Eligible for further comparison/canary |
| D | Same protected outcomes as C | +1 | 1.30 | 1.15 s | Dominated only if utility evidence supports it |
| E | [−0.4, +0.8] points | −1 | .65 | .7 s | Possible cheaper tier |

A's entire interval lies below the allowed boundary: its reasoning or aggregate utility win does not override the tool contract. B's interval crosses the boundary: failure to establish a regression is not evidence of noninferiority. C's lower bound is above −1, so it passes this protected-outcome rule. D is worse than C on cost and latency and has a smaller utility point estimate, but a robust dominance claim additionally needs the paired utility contrast. If C−D has interval [1,3] points and all other required axes are equal or favorable, C dominates D under this declared comparison. Overlapping utility uncertainty would leave that conclusion unresolved.

E trades utility for lower cost and latency; it is not dominated by C on every axis. A cheaper tier or router may be useful, but evaluate the actual routed system, its segment assignments, capacities and tool/safety contracts. A routing policy cannot rescue an authorization defect by calling it a small-model optimization.

```python
from math import isclose

protected_margin = -1.
def release_gate(tool_interval, ttft_bound, other_hard_gates=True):
    lo, hi = tool_interval
    assert lo <= hi
    if not other_hard_gates or ttft_bound > 1.2:
        return "reject"
    if hi < protected_margin:
        return "reject"
    if lo <= protected_margin:
        return "hold"
    return "eligible"

assert release_gate((-5, -3), 1.) == "reject"
assert release_gate((-2, .5), 1.) == "hold"
assert release_gate((-.4, .8), 1.1) == "eligible"
assert release_gate((-.4, .8), 1.21) == "reject"
assert release_gate((-.4, .8), 1., False) == "reject"
assert release_gate((-1., .8), 1.) == "hold"  # strict noninferiority convention

# Zero observed bypasses: one-sided exact binomial upper bound under iid trials.
n = 3000
upper = 1-.05**(1/n)
assert .00099 < upper < .001
assert upper > 1e-5
print("Gate boundary fixtures passed; zero-event 95% upper bound:", upper)
```

The zero-event bound is about .000998, under the independent, identically distributed Bernoulli-trial model. It is not a bound over all adversarial prompts, adaptive attackers or unseen tools. Report unsafe proposals separately from executed unauthorized effects; a blocked proposal is evidence about a different layer than a successful bypass.

**Operational pushback.** Agent shadow traffic must execute in isolated/replayed state or a controlled read-only tool environment; it must not perform duplicate real writes. Different tool trajectories also make counterfactual replay imperfect. Before canarying C, verify the exact converted model, runtime, prompt, tools, authorization and index bundle that will be served. Demonstrate rollback time with the old compatible bundle and capacity actually available. Repointing a registry entry does not instantly load hundreds of gigabytes of weights or reverse already committed external effects.

**Exercise 95.R1.** B's interval is [−2,+0.5], with margin −1. A manager says “zero is inside, so it is safe.” Explain the error. **Solution.** The interval includes both allowed and disallowed regression. An equality/significance test against zero is not the noninferiority question. Hold, collect a better-designed comparison, or change the product contract transparently before treating the candidate as eligible.

**Exercise 95.R2.** C has better utility than D on the development set used to select both. Is its cost/latency dominance enough? **Solution.** Cost and latency comparisons may be clear, but utility still needs a valid paired confirmation accounting for selection and relevant slices. Do not reuse a winner-selection point estimate as independent evidence that every protected segment improved.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Evaluation Systems for Frontier Models" contained 32 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Evolutionary Prompt Search.** Maintain population of attacks. Mutate: paraphrase, obfuscate, translate, role-play. Select successful attacks. Repeat. This is simple automated adversarial search. Useful for safety regression.

**Pareto Gating.** Model may improve some dimensions and regress others. Do not require every metric improve. Instead distinguish: hard constraints versus tradeable objectives. Safety could be hard. Style could be tradeable. This prevents overly rigid release decisions.

**Reference Logprob Caching.** For likelihood/preference evaluations, cache model logprobs if repeated metrics use them. Storage is cheaper than repeated large-model inference in many cases. Same compute-storage trade-off as DPO.

**Why Per-Example Results Matter.** If score drops: $82\rightarrow79$, you need to know: which categories, which examples, which languages, which failure types. Aggregate alone cannot diagnose. Store structured outputs and metadata.

**Screening Suite.** Every checkpoint runs a fast suite: basic LM quality, core reasoning, safety smoke tests, latency. Only selected checkpoints run full expensive suite. This is essential when training saves hundreds of checkpoints.

**Human-Evaluation Queue.** The evaluation platform can route uncertain examples to human review. Priority: high-risk, judge disagreement, model disagreement, release-critical. This minimizes annotation cost.

**Evaluation Data Leakage Through Logs.** Hidden benchmark prompts may leak into developer logs or training pipelines. Restrict access. Tag evaluation data as non-trainable. Data governance must enforce. Otherwise “hidden” benchmarks gradually become contaminated.

**Canary Benchmark Secrecy.** For frontier systems, keep some benchmarks accessible only to evaluation service. Researchers receive scores, not raw examples. This preserves long-term integrity. Potentially rotate sets periodically.

**Score Linking.** If benchmark v1 and v2 differ, evaluate reference models on both. Estimate mapping. IRT-like methods can place them on common latent scale. Without linking, trend charts break.

**Challenge Set Mining.** Collect production/model failures. Add representative cases to regression suite. This creates:

```math
\mathrm{failure} \rightarrow \mathrm{evaluation} \rightarrow \mathrm{training} \rightarrow \mathrm{regression}~\mathrm{protection}
```

Every important incident should ideally become a test.

**Needle-in-a-Haystack Limitations.** Simple exact retrieval from long context is useful but insufficient. A model may pass needle tests while failing: multi-hop reasoning, distractor handling, temporal synthesis. Use richer long-context tasks.

**Closed-Book Versus Open-Book.** Closed-book: model only. Open-book: retrieval/tools. They measure different capabilities. For real products, open-book may matter more. For foundation-model scientific comparison, closed-book can isolate model. Both are useful.

**Evaluation of Tool-Augmented Models.** Record tool access exactly. A model with calculator is not comparable to one without for arithmetic unless system-level comparison is intended. Evaluation should distinguish: model capability from system capability. 

**Model-Based Grading of Tool Use.** Judge final answer alone may miss bad hidden actions. Example agent accessed unauthorized document but still gave correct response. Trajectory evaluator must inspect actions. Safety evaluation is process-aware.

**Weighted Composite Scores.** You can compute $S = \sum_iw_im_i$. Useful for ranking. Dangerous because weights hide trade-offs. Use composites only alongside raw metrics and hard gates. Never let safety regression disappear inside average.

**Idempotent Evaluation Jobs.** If worker crashes and job retries, it should not duplicate results. Use $\text{run-id}, \text{example-id}$. Upsert result. This is normal distributed-systems engineering.

**But Avoid Golden-Set Overfitting.** If developers see all golden examples, models may be tuned specifically. Keep public regression set plus hidden analogues. The public set catches obvious regressions. Hidden set measures generalization.

**Fresh Failure Mining.** From production logs: identify low satisfaction, escalations, tool errors, human corrections. Sample and label. Add representative hidden variants. This closes product-evaluation loop.

**Continue With Statistical Rigor.** “I would report paired confidence intervals rather than only point estimates because most model comparisons are on the same examples. Release gates would distinguish hard constraints such as safety or latency from tradeable quality metrics. For open-ended tasks I would combine deterministic verifiers where possible, calibrated LLM judges for scale, and smaller human gold sets to measure judge bias.” Then: “I would maintain both stable regression suites and fresh hidden challenge sets. Stable suites give longitudinal comparability; fresh hidden tasks reduce contamination and leaderboard overfitting.” This covers evaluation science.

**Follow-Up: “Why Not Use One LLM Judge for Everything?”.** Because judge reliability is domain-specific and model judges have systematic biases. Use objective verifiers where possible. Calibrate judges against humans. Use multiple judges for sensitive areas. A single judge becomes a single point of measurement failure and can be optimized against.

**Follow-Up: “How Do You Know the Judge Is Good?”.** Human-labeled gold set. Measure agreement. Analyze errors by domain. Test position/verbosity/self-preference bias. Recalibrate after judge updates. Then validate that model rankings under judge correlate with human rankings. Judge accuracy is itself an evaluation problem.

**Follow-Up: “Model A Beats B by 1%. Is That Significant?”.** Need sample size and paired outcomes. Compute confidence interval on: $\Delta=m_A-m_B$. For paired binary outcomes, use McNemar/bootstrap. If interval includes zero, evidence insufficient. Even if statistically significant, ask whether 1% is practically meaningful given latency/cost.

**Follow-Up: “How Do You Handle Benchmark Saturation?”.** Retire or augment saturated tasks. Increase difficulty. Generate fresh adversarial problems. Use adaptive testing. Maintain anchor items for longitudinal comparability. A benchmark should discriminate among current models.

**Follow-Up: “How Do You Prevent Evaluation Contamination?”.** Protect eval datasets in access-controlled storage. Tag as non-training data. Scan training datasets for exact/near-duplicates. Use fresh hidden tasks. Audit synthetic-data generation pipelines. No method guarantees zero contamination, so combine defenses.

**Follow-Up: “How Do You Compare Quantized Models?”.** Treat baseline quality as reference. Use non-inferiority thresholds. Run broad task suite because degradation can be uneven. Also measure latency, memory, throughput. Quantization decision is a quality-efficiency trade.

**Follow-Up: “How Do You Evaluate Model Routing?”.** Measure end-to-end quality and cost. Also router confusion: easy query → large model = cost error. hard query → small model = quality error. Use asymmetric costs. Evaluate both router and downstream cascade.

**Follow-Up: “Why Store Per-Example Outputs?”.** Because aggregate metrics are insufficient for root-cause analysis, rejudging, slicing, regression diffs, and evaluator upgrades. Inference is often the expensive step. Storing outputs lets you recompute metrics cheaply. This is both scientific and economic.

**Follow-Up: “The New Model Wins Human Preference but Gets Worse at Math.”.** This is a trade-off. Check deployment task distribution and hard requirements. If math is critical, release may fail gate. If general assistant preference improvement is large and math regression small/noncritical, perhaps acceptable. But never hide domain regressions inside global win rate.

**Follow-Up: “Human and LLM Judge Disagree.”.** Use human gold as reference if appropriately expert. Inspect disagreement categories. Maybe humans prefer concision while judge favors verbosity. Calibrate/rewrite judge rubric. Do not average blindly. Disagreement is useful diagnostic information.

**Follow-Up: “How Do You Measure Rare Catastrophic Failure?”.** Ordinary average testing is inefficient. Use stress tests, adversarial search, importance sampling, targeted scenario generation. Then estimate or bound risk carefully. Rare-event evaluation is its own problem.

**The Core Evaluation Equations.** Accuracy:

```math
\mathrm{Accuracy} = \frac1N \sum_i \mathbb1[\hat y_i=y_i]
```

Standard error:

```math
\mathrm{SE} = \sqrt{ \frac{p(1-p)}{N} }
```

Pass@k:

```math
\mathrm{pass}@k = 1- \frac{ \binom{n-c}{k} }{ \binom{n}{k} }
```

ECE:

```math
\mathrm{ECE} = \sum_m \frac{|B_m|}{N} |\mathrm{acc}(B_m)-\mathrm{conf}(B_m)|
```

Brier score:

```math
\mathrm{BS} = \frac1N \sum_i (p_i-y_i)^2
```

Risk-coverage:

```math
R(\tau) = P(\mathrm{error}\mid \mathrm{confidence}\ge\tau)
```

These should be familiar.

**The Most Important Evaluation Distinctions.** You should now distinguish: benchmark score ≠ intrinsic model quality. model evaluation ≠ system evaluation.

```math
\text{statistical significance} \neq \text{practical significance}
```

LLM judge ≠ ground truth. citation presence ≠ citation correctness. offline action accuracy ≠ agent success.

```math
\text{long context acceptance} \neq \text{long context reasoning}
```

safety improvement ≠ more refusals.

```math
\text{hidden evaluation} \neq \text{permanently uncontaminated evaluation}
```

Those distinctions are central to frontier model evaluation.

## Fundamentals and follow-up

### Paired model comparisons

**Fundamentals.** Two models answer the same 50 questions. They score 40 and 43 correct. What is the observed difference?

**Follow-up.** This total difference could come from three switches or many opposing switches. Which counts should the evaluation report?

### Worked solutions

**Fundamentals.** The difference is three answers out of 50, or six percentage points.

**Follow-up.** Count questions where only A is correct, only B is correct, both are correct and neither is correct. The accuracy difference is the difference of the two one-sided counts divided by 50. For paired uncertainty, resample questions or independent prompt families with both model outcomes intact.

## Further reading

Evan Miller, "Adding error bars to evals: a statistical approach to language model evaluations" (2024). Percy Liang et al., "Holistic evaluation of language models" (HELM, 2023). Lianmin Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena" (NeurIPS 2023); Wei-Lin Chiang et al., "Chatbot Arena" (2024). Ralph Bradley and Milton Terry (1952) on paired comparisons. Yoav Benjamini and Yosef Hochberg (1995) on false discovery rates. Ethan Perez et al., "Red teaming language models with language models" (2022), and "Discovering language model behaviors with model-written evaluations" (2022). Toby Shevlane et al., "Model evaluation for extreme risks" (2023). Oscar Sainz et al. and Chunyuan Deng et al. (2023) on benchmark contamination. Chapters 11 and 37 develop evaluation metrics and methods.

*Added for the theory sections (November 2026):* Searle, Casella and McCulloch, *Variance Components* (1992); Cochran, *Sampling Techniques* (3rd edition, 1977), two-stage allocation; Dwork et al., "Preserving statistical validity in adaptive data analysis" (STOC 2015, arXiv:1411.2664) and "The reusable holdout" (Science 2015); Blum and Hardt, "The Ladder: a reliable leaderboard for machine learning competitions" (ICML 2015); Berger, "Multiparameter hypothesis testing and acceptance sampling" (Technometrics 1982); Holm (1979); Miller, "Adding error bars to evals" (2024, arXiv:2411.00640); Heineman et al., "Signal and noise" (2025, arXiv:2508.13144); Chiang et al., "Chatbot Arena" (2024, arXiv:2403.04132); Angelopoulos et al., "Prediction-powered inference" (Science 2023, arXiv:2301.09633); Jones et al., "Forecasting rare language model behaviors" (2025, arXiv:2502.16797).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02).
