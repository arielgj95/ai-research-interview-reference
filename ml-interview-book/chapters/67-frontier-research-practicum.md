# A research practicum for frontier-model interviews

A student trained on imperfect labels beats its teacher on a held-out test. What would convince you that the gain is real? You would want to know who supplied the test labels, which mistakes the student corrected, and whether it could still do so on a new set of tasks. An experiment earns its place when two plausible explanations predict different results.

The cases in this chapter let you practice making that distinction. Before reading a solution, write down the outcome you would measure, the cases you would compare, and the result that would change your mind. The examples use synthetic data so you can check what happened against a known answer.

## Weak-to-strong learning: when can a student exceed its labels?

Suppose the true binary label is $y=f(c)$, where $c$ is the feature that determines the target in this example. The weak label $\tilde y$ equals $y$ with probability $1-\eta$ and is flipped with probability $\eta$, independently of the input. Take $0< \eta<1/2$. For a fixed input with true label $y=1$, the expected cross-entropy for a student's prediction $p$ is

```math
\ell(p)=-(1-\eta)\log p-\eta\log(1-p),
\qquad
\ell'(p)=-\frac{1-\eta}{p}+\frac{\eta}{1-p}.
```

Setting the derivative to zero gives $`p^*=1-\eta`$. The second derivative is positive on $(0,1)$, so this is the unique minimizer. For $y=0$, it is $`p^*=\eta`$. Thresholding at one half recovers the true class in the population limit. Thus weak-label accuracy $1-\eta$ is not a universal ceiling on the student's true accuracy. The student pools information over examples rather than copying each individual error. Its probability output is nevertheless miscalibrated for the deterministic true label: recovering the decision boundary is not recovering the full true conditional distribution.

This conclusion requires structure. Independent noise, enough data, an appropriate representation and successful optimization are doing the work. With instance-dependent flips, the weak supervisor may be consistently wrong on a whole region. If every label in that region is reversed, weak labels alone cannot tell the student which orientation is correct. A sufficiently flexible student can memorize weak errors. A pretrained representation or inductive bias can help, but merely being larger does not identify the truth.

### Recover the ranking and still miss calibration

Now allow some uncertainty in the true label. Let $p(x)=P(Y=1\mid X=x)$ and suppose a separate procedure independently flips the label with probability $\eta$. The weak label is positive in two disjoint ways: a true positive survives the flip with probability $(1-\eta)p(x)$, or a true negative is flipped with probability $\eta(1-p(x))$. Adding gives $\tilde p(x)=\eta+(1-2\eta)p(x)$. Since $1-2\eta>0$, ordering inputs by this score preserves the true order, and the threshold $1/2$ makes the same decisions.

For $\eta=0.1$, two groups with true positive rates of 0.2 and 0.8 have weak-label positive rates of 0.26 and 0.74. The ranking holds and the two groups remain on opposite sides of the decision threshold. A gold audit can still detect the 0.06 probability error in each group. If $\eta$ is known and constant, solving the displayed equation recovers $p(x)=(\tilde p(x)-\eta)/(1-2\eta)$. If flip rates depend on the input, that one correction no longer applies. Keep gold labels for checking the probability estimates, even when the ranking already looks good.

**Worked counterfactual.** Let a weak teacher be right on 75% of a balanced binary population and wrong on the remaining 25%. World A treats the latent class $c$ as truth; world B treats the teacher's deterministic output as truth. The observed weak-labelled training set can be identical in both worlds. An algorithm receiving only that set cannot certify that departing from the teacher improves truth in both. State what extra assumption or independently labelled evaluation distinguishes the worlds. This is why an observed weak-to-strong gain on some benchmarks is evidence about that setup, not a general solution to supervising an arbitrarily more capable model.

**Experiment design.** Compare: weak supervisor; student trained on weak labels; the same student trained on gold labels as an experimental reference; and a no-training or matched-compute baseline. Keep the student initialization fixed across paired conditions and vary several seeds. Split by task family or entity so near duplicates do not bridge train and test. Preserve a gold holdout that never chooses hyperparameters. Stratify results by teacher error type, not only overall accuracy. Independent random flips test denoising; systematic label inversion tests whether the gain survives teacher bias. Add a representation ablation to distinguish denoising through pretraining from access to more weak-labelled data.

Define performance-gap recovery for a higher-is-better metric as $(S-W)/(G-W)$, where $W$ is weak performance, $S$ weak-supervised student performance and $G$ gold-supervised student performance. For $W=0.70$, $S=0.82$, $G=0.90$, recovery is 0.60. It is not “60% accuracy.” The metric is unstable when $G-W$ is near zero, can be negative, and can exceed one if the experimental gold baseline underperforms. Report the three raw measurements and uncertainty as well. Do not clip inconvenient ratios into $[0,1]$ and conceal the underlying result.

### The misfit inequality

Charikar, Pabbaraju and Shiragur (2024, "Quantifying the gain in weak-to-strong generalization", arXiv:2405.15116) give a clean sufficient condition for a gain, in the regression setting with squared loss. Let $f^\ast$ be the target, $g$ the weak model's predictions, and $\mathcal F$ the set of functions the strong model can represent on top of its fixed representation. Train the strong model on weak labels by minimizing $\mathbb E[(f-g)^2]$ over $f\in\mathcal F$, and call the minimizer $\hat f$. Write $\Vert h\Vert^2=\mathbb E[h(X)^2]$ for the population norm.

**Proposition.** If $\mathcal F$ is convex and contains $f^\ast$, then

```math
\Vert\hat f-f^\ast\Vert^2\le\Vert g-f^\ast\Vert^2-\Vert\hat f-g\Vert^2:
```

the strong model's error is below the weak model's error by at least the *misfit*, the strong model's error on the weak labels.

*Proof.* $\hat f$ is the projection of $g$ onto the closed convex set $\mathcal F$, so for every $h\in\mathcal F$ the first-order condition $\mathbb E[(g-\hat f)(h-\hat f)]\le0$ holds (otherwise moving from $\hat f$ towards $h$ would reduce the distance to $g$). Expanding $\Vert h-g\Vert^2=\Vert h-\hat f\Vert^2+\Vert\hat f-g\Vert^2-2\mathbb E[(g-\hat f)(h-\hat f)]$ and using the condition gives $\Vert h-g\Vert^2\ge\Vert h-\hat f\Vert^2+\Vert\hat f-g\Vert^2$. Take $h=f^\ast$. $\square$

The result explains the empirical rule that weak-to-strong gains track the disagreement between student and teacher, and it makes the assumptions visible. The inequality is about population risk; with finite data the estimation error of $\hat f$ enters. It needs the strong class to contain the target (*realizability*): the part of the weak error that the strong model cannot fit is removed because the strong model cannot represent it. If $\mathcal F$ misses part of $f^\ast$, the projection discards that part of the truth together with the teacher's errors, and the student can end up worse than the teacher while disagreeing with it a lot. And it says nothing about the case of the earlier worked counterfactual, where the teacher's errors lie inside the strong class: then $\hat f$ fits them and the misfit is zero. Lang, Sontag and Vijayaraghavan (2024, arXiv:2405.16043) analyse the complementary mechanisms of pseudolabel correction and coverage expansion for classification.

```python
# Laboratory: the misfit inequality for weak-to-strong training (squared loss, convex strong class).
import numpy as np
ws_rng = np.random.default_rng(6701)
n, d = 400_000, 8
Z = ws_rng.standard_normal((n, d))                          # the strong model's representation
beta = ws_rng.standard_normal(d)
f_star = Z @ beta                                           # target: linear in the strong representation
eta = 0.8 * np.sin(2 * Z[:, 0]) + 0.5 * Z[:, 1] * Z[:, 2] + 0.5 * ws_rng.standard_normal(n)
g = f_star + eta                                            # weak labels: target plus structured and random error
def report(cols, label):
    F = Z[:, cols]; f_hat = F @ np.linalg.lstsq(F, g, rcond=None)[0]   # least squares = projection onto the class
    err_w, err_s, misfit = np.mean((g - f_star) ** 2), np.mean((f_hat - f_star) ** 2), np.mean((f_hat - g) ** 2)
    print(f"{label}: weak error {err_w:.3f}, strong error {err_s:.3f}, gain {err_w - err_s:+.3f}, misfit {misfit:.3f}; "
          f"err_s <= err_w - misfit: {err_s <= err_w - misfit + 1e-6}")
report(list(range(d)), "class contains the target     ")
report(list(range(5)), "class misses three directions ")
```

With a linear target in an eight-dimensional representation and weak labels carrying nonlinear and random errors, projecting the weak labels onto the full linear class reduced the error from 0.825 to 0.047; the gain, 0.778, equals the misfit, because projection onto a linear subspace makes the inequality an equality. When the class omits three of the target's directions, the student's error rose to 1.869, a loss of 1.044, while the misfit grew to 2.598, and the inequality failed, as the proposition allows once realizability is dropped.

## Scalable oversight: selection, auditing and control

An oversight protocol uses limited trusted effort to evaluate or improve less trusted work. Debate proposes competing critiques; amplification decomposes a hard judgment into easier subjudgments; recursive methods repeat that construction. Their hypotheses require testing: whether the judge can recognize a valid argument, whether decomposition preserves the task, whether correlated errors survive consensus, and whether optimization learns to exploit the evaluator. Agreement among copies is not independent verification if the copies share a blind spot.

**A concrete review policy.** Suppose 2% of submitted items contain a defect. A monitor flags 80% of defective items and 1% of clean items. Then

```math
P(\text{flag})=0.02(0.80)+0.98(0.01)=0.0258,
\qquad
P(\text{defect}\mid\text{flag})=\frac{0.016}{0.0258}\approx0.6202.
```

The 80% sensitivity is not the probability a flag is correct. If a trusted reviewer perfectly fixes every flagged defect, the unconditional residual-defect probability is $0.02(1-0.80)=0.004$. This calculation assumes the monitor rates apply to the deployment population, every flag is reviewed, review fixes all flagged defects, and review itself creates no new defect. Change any of those assumptions and the answer changes. If only unflagged items are released, their conditional defect rate is $0.004/0.9742$, a different denominator. Risk also depends on consequences; one severe defect and a minor formatting error should not share an undifferentiated count.

Selecting only suspicious cases for annotation biases a naive prevalence estimate. Let item $i$ have unknown binary defect label $y_i$ and independently be audited with known probability $a_i>0$. With audit indicator $I_i$, the Horvitz–Thompson estimate is

```math
\hat\mu=\frac{1}{N}\sum_i\frac{I_i y_i}{a_i},
\quad
\mathbb{E}[\hat\mu]=\frac{1}{N}\sum_i y_i,
\quad
\mathrm{Var}(\hat\mu)=\frac{1}{N^2}\sum_i\frac{1-a_i}{a_i}y_i^2.
```

The variance expression here assumes independent Bernoulli inclusion, not fixed-size sampling. Fixed-size or clustered designs require their actual joint inclusion probabilities or an appropriate design-based variance. If any region has zero audit probability, defects there are unidentifiable from these data. Adding a random audit stream protects against a monitor that confidently overlooks a whole failure class. Review labels can themselves be wrong; agreement and adjudication procedures are part of the measurement design.

**Worked audit.** Among 1,000 items, 40 are high-score and contain 16 defects; 960 are low-score and contain 4 defects. Audit every high-score item and independently 10% of low-score items. Expected audit count is $40+96=136$, not a hard cap. The expected raw defect count in the audited subset is 16.4, so dividing it by the expected audit size would suggest about 12.1%, rather than the population's 2%. That ratio of expectations is illustrative and is not the exact expectation of the random sample proportion. The weighted estimate is unbiased at 2%, with variance $4(0.9/0.1)/1000^2=0.000036$. If a hard budget is required, choose a fixed-size stratified design and derive its corresponding variance.

For a control experiment, separate an adversary's protocol-development tasks from a held-out evaluation set. Fix the protocol, budget and allowed observations before evaluating it. Compare usefulness at a given risk budget or risk at a given usefulness level; refusing every task is a trivial safety policy with no useful output. Include monitoring-only, trusted-only, random-audit and editing baselines where meaningful. Test an adaptive adversary against the complete protocol within a contained evaluation environment. Success on a finite test distribution does not establish safety against all strategies or all future capabilities.

### A quantitative model of a control protocol

Greenblatt, Shlegeris, Sachan and Roger (2023, "AI control: improving safety despite intentional subversion", arXiv:2312.06942) evaluate protocols in which an untrusted capable model does the work, a weaker trusted model and a small budget of trusted human auditing oversee it, and a red team plays the untrusted model trying to get one sabotaged output (a backdoored solution) past the protocol. Safety is the probability that the protocol never accepts a sabotaged output, measured against the red team's best strategy, and usefulness is the share of the untrusted model's performance retained. A simple stochastic model shows why the choice of protocol matters more than the size of the audit budget.

**Upfront auditing.** Audit the first $aN$ of $N$ tasks and accept the rest unaudited. If the attacker sabotages each task independently with probability $p$, it wins when no attack falls in the audited prefix and at least one falls after it: $P(\text{red wins})=(1-p)^{aN}(1-(1-p)^{(1-a)N})$. With $x=pN$ and $N$ large this is $e^{-ax}(1-e^{-(1-a)x})$, maximized where $e^{-(1-a)x}=a$, at $x=\ln(1/a)/(1-a)$, giving

```math
\text{safety}=1-(1-a)a^{a/(1-a)},
```

which is about 0.095 for a 2% budget. A rare attacker almost surely passes the audited prefix; the budget buys little because it is spent without information.

**Trusted monitoring.** Let the trusted model score each output, audit the outputs whose score exceeds the benign 98th percentile (so the budget is spent on the 2% most suspicious benign outputs), and suppose attacks score higher by a separation $d'$ in standard-deviation units. An attack is then audited with probability $q=\bar\Phi(\bar\Phi^{-1}(a)-d')$, where $\bar\Phi$ is the standard normal tail. If one accepted sabotage loses the game and a caught one ends it, the attacker's best strategy is to attack once, and safety equals $q$: 0.15, 0.48 and 0.83 for $d'=1,2,3$. The model omits most of what makes the real evaluation hard (attack selection on tasks where the monitor is weak, collusion, the cost of false positives, trusted editing and untrusted monitoring), and its numbers are not those of the paper; what it shows is the structure: safety is determined by the monitor's separation at the audit budget's false-positive rate, and an evaluation must use an adaptive red team, because a protocol is only as safe as against the attacker's best response.

```python
# Laboratory: a stochastic model of a control protocol with a 2% audit budget.
import numpy as np
from scipy import stats
ct_rng = np.random.default_rng(6702)
N, a = 1000, 0.02
# Upfront auditing: the first aN tasks are audited. The attacker attacks each task independently with probability p.
p_grid = np.linspace(1e-4, 0.05, 2000)
red = (1 - p_grid) ** (a * N) * (1 - (1 - p_grid) ** ((1 - a) * N))
p_best = p_grid[red.argmax()]
x = np.log(1 / a) / (1 - a)
print(f"upfront auditing: attacker's best p = {p_best:.4f} (asymptotic {x / N:.4f}); safety {1 - red.max():.3f} "
      f"(asymptotic 1 - (1-a) a^(a/(1-a)) = {1 - (1 - a) * a ** (a / (1 - a)):.3f})")
sims = []
for _ in range(20_000):
    att = np.flatnonzero(ct_rng.random(N) < p_best)
    sims.append(len(att) > 0 and att[0] >= a * N)          # red wins: first attack falls after the audited prefix
print(f"  simulated safety {1 - np.mean(sims):.3f}")
# Trusted monitoring: audit the tasks whose suspicion score exceeds the benign 98th percentile.
for dprime in (1.0, 2.0, 3.0):
    q = stats.norm.sf(stats.norm.isf(a) - dprime)          # probability an attack is flagged and audited
    caught = []
    for _ in range(20_000):
        score = dprime + ct_rng.standard_normal()          # the attacker attacks the first task it can
        caught.append(score > stats.norm.isf(a))
    print(f"trusted monitoring, separation d' = {dprime}: safety = P(first attack audited) = {q:.3f}, simulated {np.mean(caught):.3f}")
```

Optimizing the attack rate numerically gave $p=0.0040$ per task and safety 0.095, equal to the asymptotic formula, and 20,000 simulated deployments gave 0.095. For trusted monitoring the formula gave 0.146, 0.479 and 0.828 for the three separations, against simulated 0.145, 0.480 and 0.832.

## Evaluating agents without confusing attempts, tasks and policies

An agent's performance depends on the environment, tool permissions, observation format, timeouts, model checkpoint, scaffolding, retry policy and token budget. Freeze and log those along with the model. A deterministic tool stub can expose an environment-state bug more clearly than another benchmark average. A run that modifies its evaluation workspace can affect later runs; reset state or deliberately model persistent state. Count failed tool calls, expired budgets and malformed outputs in the declared denominator.

For a task with independent per-attempt success probability $p$, a policy allowing $k$ attempts has success probability $1-(1-p)^k$. With $p=0.2$ and $k=5$, this is $0.67232$. Five highly correlated attempts can be much less useful. If all attempts share one latent success/failure outcome, the probability remains 0.2. Reporting the best of five as “single-run success” confounds the policy and compute budget. To estimate pass at $k$, generate $n$ independent attempts from the same per-task policy, with $1\le k\le n$, and count the $c$ successes. Of the $\binom{n}{k}$ subsets of attempts, exactly $\binom{n-c}{k}$ contain only failures, with the convention that this count is zero when there are fewer than $k$ failures. Therefore the fraction of subsets that pass is $1-\binom{n-c}{k}/\binom{n}{k}$. Before collecting the $n$ attempts, any fixed subset of $k$ has the same success probability as a fresh batch of $k$ attempts. Taking the mean over subsets preserves that expectation, so the estimator is unbiased for the declared protocol. For example, with $n=5$, $c=2$ and $k=2$, three of ten pairs contain only failures and the estimate is $0.7$. A second attempt that adapts to the first outcome belongs to a different policy. Evaluate the full retry procedure as one unit.

The standard errors, clustering and paired-comparison sample sizes of Chapter 62's section on the statistics of evaluation scores apply directly. Repeated runs of the same task are not new task families. If tasks are independent sampling units but runs within a task are correlated, uncertainty should resample or aggregate at the task level. A hierarchical bootstrap may resample tasks, then runs within tasks, if that matches the target population. Stratify by task family to show where gains originate. With only one repository, seed repetition measures run variability on that repository, not generalization across repositories.

### Compare the answers the user would actually receive

**Prompt.** You are evaluating a document assistant on six independently sampled tasks. Each task allows three calls. Policy A uses all three calls to produce candidates, then chooses one with an existing scorer. Policy B uses one call to draft an answer and two to revise it. An independent grader can check the final answer against the required document facts. How should you compare the policies?

Give both policies the same task and the same call limit. Also record tokens and latency, since three calls can have different costs. Reset the workspace before each run. Keep the scorer that chooses A's answer fixed before the evaluation and keep the independent grader out of that choice. Include every task in the denominator, even when a policy returns no usable answer within budget.

| Task | A generated a correct candidate | A delivered a correct answer | B delivered a correct answer |
| --- | --- | --- | --- |
| 1 | Yes | Yes | Yes |
| 2 | Yes | No | Yes |
| 3 | Yes | No | No |
| 4 | No | No | No |
| 5 | Yes | Yes | No |
| 6 | Yes | No | Yes |

For A, an oracle that could identify every correct candidate would succeed on five of six tasks. The deployed selection rule succeeds on two. The three tasks with a correct candidate that A failed to deliver tell you where to inspect the scorer. For B, judge the result after the whole revision procedure, including timeouts and abandoned revisions. Its final answer succeeds on three of six tasks.

The paired comparison uses each task once. B wins on tasks 2 and 6. A wins on task 5. The remaining three tasks agree. B therefore gains $(2-1)/6=1/6$, about 17 percentage points in this sample. Only three tasks distinguish the policies. Under an independent-task null with equal chances of either policy winning a discordance, the count of B wins is like three fair coin flips. The outcomes with at most one win or at least two cover the entire sample space, so the exact two-sided p-value is 1. Six tasks give too little evidence for a firm launch decision. On a larger sample, keep both policies' results together when estimating uncertainty. If a batch of tasks was derived from the same document template, account for that grouping rather than treating every row as independent. If the intended product lets users inspect all three candidates, define and measure that product outcome separately. [Anthropic's guide to agent evaluations](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)

```python
task_outcomes = [
    (True, True, True),
    (True, False, True),
    (True, False, False),
    (False, False, False),
    (True, True, False),
    (True, False, True),
]
oracle_hits = sum(oracle for oracle, _, _ in task_outcomes)
a_hits = sum(a for _, a, _ in task_outcomes)
b_hits = sum(b for _, _, b in task_outcomes)
b_wins = sum(b and not a for _, a, b in task_outcomes)
a_wins = sum(a and not b for _, a, b in task_outcomes)
assert (oracle_hits, a_hits, b_hits, b_wins, a_wins) == (5, 2, 3, 2, 1)
assert b_hits - a_hits == b_wins - a_wins
```

**Paired comparison.** On the same tasks, let $b$ be baseline-only successes and $c$ new-only successes. The accuracy difference is $(c-b)/N$. If tasks are independent and each discordant result is equally likely to favor either method under the null, then, conditional on $b+c$, the number of new-only successes has a binomial distribution with success probability one half. This gives an exact two-sided test. If tasks share a family or fixture that induces dependence, base uncertainty on independent family-level units or use a design that accounts for the dependence. For $b=4$, $c=16$, $N=100$, the improvement is 12 percentage points and the exact two-sided p-value is about 0.0118. Treating the two accuracies as independent discards pairing; treating every retry as an independent task exaggerates precision. Statistical significance does not establish operational significance: include latency, tool cost, failure severity and the predeclared decision threshold.

**Zero observed failures.** For $n$ independent identically distributed Bernoulli trials with zero failures, a one-sided 95% exact upper bound solves $(1-q)^n=0.05$, giving $q_U=1-0.05^{1/n}$. At $n=300$, it is about 0.00994. It bounds the trial failure probability under the sampling assumptions, not the probability that the system is universally safe. Repeated prompts from a single template, adaptation against the test set and a deployment distribution shift invalidate the simplest interpretation. Preserve a held-out final set after protocol search; if many variants are screened on the same set, that set is development data.

## Mechanistic hypotheses and faithful explanations

A probe can decode a feature that the model never uses. A simple linear example makes this distinction explicit. Let hidden state be $h=(c,s)$ and output logit be $z=2c$, while the observational dataset has $s=c$. A probe using only $s$ predicts the class perfectly. Intervening on $s$ with $c$ fixed does not change $z$ at all. Conversely, setting $c$ to zero changes the logit. Probe accuracy establishes information availability in this dataset, not a causal pathway to the output.

Activation patching replaces an internal activation from one run with that from another and measures an outcome. State which token positions, layers and components are patched, and what baseline constitutes “no effect.” A positive effect can reflect a generic distribution shift or damage rather than a clean semantic mechanism. Use matched controls, unrelated features, alternative baselines and multiple prompt families. Restoring an answer with one patch does not establish that the patched component is necessary in every context; redundant pathways can compensate. An ablation that destroys all capabilities does not isolate the desired circuit.

For chain-of-thought faithfulness, separate whether the text helps produce the answer from whether it accurately reports the underlying computation. Perturb a proposed decisive intermediate fact, preserve irrelevant wording as a control, and measure answer changes. Conversely, alter an irrelevant surface cue while holding the reasoning task constant. An intervention on the visible explanation can change the subsequent model computation simply by changing its input; this alone does not show that the original explanation described the computation that originally caused the answer. Temporal order, intervention target and the model's opportunity to recompute matter.

Weak supervision, monitoring and interpretability share an identification problem: the observed output can support several mechanisms. A strong research answer names at least one alternative and an experiment where it predicts a different result. Avoid treating a plausible story as the only story consistent with the numbers.

![Research claims need a specified intervention, an independent measurement and a decision; a passing numerical check supports only its stated claim.](../diagrams/interview-research-evidence.pdf)

### Causal abstraction and interchange interventions

A mechanistic claim says that the network implements a high-level algorithm: some internal representation stores a high-level variable, and the rest of the network uses it as the algorithm does. Geiger et al. ("Causal abstractions of neural networks", NeurIPS 2021; "Causal abstraction: a theoretical foundation for mechanistic interpretability", arXiv:2301.04709) make this precise. A high-level causal model is an *abstraction* of the network under an alignment between its variables and sets of neurons if every intervention on the high-level variables has the same effect on the output as the corresponding intervention on the aligned neurons. The test is the *interchange intervention*: run the network on a base input, replace the aligned neurons with their values on a source input, and check that the output equals the high-level model's output when its variable is set to the value it takes on the source. The share of base–source pairs on which they agree is the *interchange-intervention accuracy*. A probe establishes only that information is present; the interchange test establishes that it is used in the hypothesized role. Searching for the alignment as a rotation of the representation (distributed alignment search) extends the test to variables that are not aligned with individual neurons.

```python
# Laboratory: interchange interventions test a causal hypothesis that a probe cannot.
import numpy as np, itertools
def hidden(a, b): return np.array([a + b, a - b], float)             # two hidden units
def output(h): return 1 - (h[0] - 1) ** 2                            # reads only unit 0: XOR for binary inputs
inputs = list(itertools.product((0, 1), repeat=2))
assert all(output(hidden(a, b)) == (a ^ b) for a, b in inputs)
# A (nonlinear) probe on unit 1 decodes XOR perfectly: |a - b| = a XOR b.
print("probe on unit 1 decodes XOR:", all(abs(hidden(a, b)[1]) == (a ^ b) for a, b in inputs))
def iia(unit):
    """High-level model: S = a + b, output 1 if S == 1. Hypothesis: S is stored in `unit`. Patch that unit from a
    source input into a base input and check the output against the high-level counterfactual (S from the source)."""
    hits = 0
    for base, src in itertools.product(inputs, repeat=2):
        h = hidden(*base); h[unit] = hidden(*src)[unit]
        hits += output(h) == (1 if sum(src) == 1 else 0)
    return hits / len(inputs) ** 2
print(f"interchange-intervention accuracy: S in unit 0 = {iia(0):.3f}; S in unit 1 = {iia(1):.3f}")
```

The toy network computes XOR through a hidden unit holding $a+b$; a second unit holds $a-b$, from which a probe also decodes XOR perfectly. The interchange test separates the two readings: aligning the high-level sum with the first unit gives an accuracy of 1.000, and aligning it with the second unit gives 0.500, the agreement expected by chance on these inputs.

**Chain-of-thought monitorability.** A 2025 position paper by researchers from several laboratories (Korbak et al., "Chain of thought monitorability: a new and fragile opportunity for AI safety", arXiv:2507.11473) argues that reasoning written in natural language offers a monitoring opportunity because models currently need to externalize hard reasoning, and that training pressure on the reasoning text can remove it; Baker et al. (2025, arXiv:2503.11926) reported that optimizing a reasoning model against a chain-of-thought monitor reduced detected reward hacking while leaving some of it undetected, with intent hidden from the monitor. Both are cited at the level of their abstracts. They connect to the faithfulness tests above: a monitor is useful only while the text it reads is causally involved in the behaviour it is meant to catch.

## From a paper to a defensible experiment

First reproduce a small reference behavior and its evaluation before changing the method. For an optimization paper, compare update counts, tokens, total training compute, tuning budget and wall time; none is interchangeable with all the others. For a retrieval paper, keep corpus versions, retrieval depth and reranking budget fixed or expose the change. For reasoning RL, separate reward correctness, rollout sampling, length, filtering, policy lag, optimizer and evaluation budgets. A supposed algorithm gain may be a curriculum, data or compute gain; it can still be useful, but label the source of improvement accurately.

Use a factorial comparison when two interventions might interact. If baseline score is 60, A gives 66, B gives 64 and A+B gives 75, the difference-in-differences interaction is $75-66-64+60=5$ points on that score scale. The interaction depends on scale and does not, by itself, identify a biological-style or architectural mechanism. Pair seeds or task samples where appropriate; report run variability and uncertainty, rather than choosing the best seed. Reserve a tuning budget for every method and record failed runs instead of silently excluding them.

A useful replication packet contains a dataset manifest with hashes, immutable split identifiers, environment and dependency versions, training/evaluation configurations, random seeds and determinism settings, checkpoints or an explicit retention policy, raw per-task results, resource measurements and a command that produces the summary. Hardware nondeterminism can remain even with a seed. Define acceptable numerical tolerances and which conclusions should be invariant. Distinguish a numerical check from a performance benchmark, a simulated rank from a distributed run, and a pilot from a scale claim.

In an interview defence, finish with a decision: continue, revise the hypothesis, collect a missing measurement or stop. For example, if a monitor's apparent gain disappears under random auditing, the next experiment should study its missed population, not merely tune its threshold again. If an algorithm wins only after double the compute, report the quality/cost frontier. If an effect survives random seeds but not a task-family holdout, narrow the generalization claim.

## Implementation laboratory

The calculations below check exact identities, a selection-bias example, a paired test and an observational-versus-causal counterexample. They use the ground truth of synthetic finite populations. No safety claim about a deployed model follows from passing them.

```python
import math
import numpy as np
from scipy.stats import binomtest

eta = .25
p_star = 1 - eta
derivative = -(1-eta)/p_star + eta/(1-p_star)
assert abs(derivative) < 1e-12
grid = np.linspace(.001,.999,999)
loss = -(1-eta)*np.log(grid) - eta*np.log1p(-grid)
assert abs(grid[np.argmin(loss)] - p_star) < .002
assert p_star > .5 and eta < .5
recovery = (.82-.70)/(.90-.70)
assert math.isclose(recovery, .60)

flag = .02*.8 + .98*.01
precision = .02*.8/flag
residual = .02*(1-.8)
assert math.isclose(flag, .0258)
assert math.isclose(residual, .004)
assert math.isclose(precision, .6201550387596899)

# All 40 high-score items are audited; low-score inclusion is independent.
y = np.zeros(1000)
y[:16] = 1
y[40:44] = 1
a = np.full(1000, .1)
a[:40] = 1
exact_mean = y.mean()
exact_variance = np.sum((1-a)/a*y*y)/len(y)**2
assert math.isclose(exact_mean, .02)
assert math.isclose(exact_variance, .000036)
assert math.isclose(a.sum(), 136)
rng = np.random.default_rng(67)
estimates = np.array([np.sum((rng.random(1000)<a)*y/a)/1000
                      for _ in range(10000)])
assert abs(estimates.mean()-exact_mean) < 5*math.sqrt(exact_variance/10000)
assert math.isclose(1-(1-.2)**5, .67232)
assert math.isclose(1-math.comb(7,2)/math.comb(10,2), 24/45)

b, c, tasks = 4, 16, 100
paired_p = binomtest(c, b+c, .5).pvalue
assert math.isclose((c-b)/tasks, .12)
assert .011 < paired_p < .013
zero_upper = 1-.05**(1/300)
assert .0099 < zero_upper < .0100
assert math.ceil(math.log(.05)/math.log(.999)) == 2995
assert binomtest(10,20,.5).pvalue == 1
assert 75-66-64+60 == 5

c_feature = np.array([-1., 1.])
s_feature = c_feature.copy()
logit = 2*c_feature
assert np.array_equal(s_feature > 0, logit > 0)
patched_s = -s_feature
patched_logit = 2*c_feature  # Structural equation does not use s.
assert np.array_equal(patched_logit, logit)
assert not np.array_equal(patched_s > 0, logit > 0)
print('Research checks: noisy labels, weighted auditing, paired tests and causal control pass')
print(f'gap recovery {recovery:.2f}; paired p {paired_p:.6f}; zero-failure bound {zero_upper:.6f}')
```

## Hard interview questions with worked answers

**Q1. A student beats its weak teacher. Have you solved scalable oversight?** No. The noisy-label derivation shows one mechanism that permits improvement, while instance-dependent errors show a limitation. Test structured blind spots, gold-held-out tasks and representation controls. **Follow-up:** if human judges cannot evaluate the hardest deployment cases, describe what surrogate experiment tests and which extrapolation remains unvalidated.

**Q2. A monitor catches 80% of defects. Is its precision 80%?** Not without prevalence and false-positive rate. Under the worked values it is about 62.0%. Review workload is 2.58% of submissions, while residual unreviewed defect prevalence is 0.4% of all submissions under perfect flagged-item correction. **Follow-up:** limited review capacity requires a policy for the excess flags and a fresh risk calculation.

**Q3. Why audit low-score items when suspicious ones contain more defects?** Concentrating all effort on suspicious items may discover many defects but cannot estimate missed defects in a never-audited region. A positive random inclusion probability enables weighted population estimation. **Wrong answer:** score calibration on previously flagged items certifies the entire population. **Follow-up:** clustered sampling and annotation errors require changes to the estimator or its uncertainty.

**Q4. Five attempts raise success from 20% to 67%. Is the new model better?** Under independent attempts this can be the same model with a five-attempt policy. Compare both models under matched attempt, token, tool and wall-time budgets. Measure correlation and count every attempt. **Follow-up:** if a verifier selects outputs, include its error rate and cost; an oracle best-of-five result is a different system.

**Q5. A probe perfectly detects a concept, but ablation has no effect. Is the experiment inconsistent?** No. The concept can be decodable but unused, or a redundant pathway can compensate. In the toy example, the probe uses $s$ while the output uses $c$. Use targeted interventions, controls and multiple contexts to distinguish these explanations. **Follow-up:** broad damage after ablation does not establish a concept-specific causal mechanism either.

**Q6. A method is significant on one benchmark after 30 development variants. What is the next result to obtain?** An untouched confirmation set evaluated under a frozen selection rule, with the true unit of independence and matched budgets. The development p-value does not account for selection among variants. **Follow-up:** a new random seed on the same repeatedly inspected tasks may test training variability but does not create a fresh task-distribution holdout.

## Exercises

**Exercise 67.1.** For symmetric weak-label flip probability 0.4 and a deterministic true positive, derive the cross-entropy-optimal prediction and its thresholded class.

*Solution.* The derivative vanishes at $p=0.6$ and the second derivative is positive. Thresholding at 0.5 predicts positive correctly in the population model. At flip probability 0.5 the label supplies no directional information; above 0.5 the ordinary threshold follows the wrong orientation unless extra information permits inversion.

**Exercise 67.2.** A weak score is 0.8, gold-supervised score 0.81 and student score 0.82. Compute gap recovery and interpret it.

*Solution.* Recovery is 2. The student exceeded this gold-supervised experimental baseline by 0.01, and the small denominator makes the ratio sensitive to noise. Report all three scores and uncertainty; do not call the ratio impossible or cap it at one.

**Exercise 67.3.** If a low-score defect has audit probability 0.1, what is its contribution to the numerator of the weighted defect total when selected? What if its audit probability is zero?

*Solution.* It contributes 10 when selected and zero otherwise, so expected contribution is one. At zero probability no inverse weight is defined and that region's prevalence cannot be estimated without additional assumptions or auditing.

**Exercise 67.4.** Derive the number of independent zero-failure trials needed for a one-sided 95% bound of at most 0.001.

*Solution.* Require $1-0.05^{1/n}\le0.001$, equivalent to $n\ge\log(0.05)/\log(0.999)$. Rounding up gives 2,995 trials. This statement depends on a fixed i.i.d. trial population and does not establish a distribution-free safety guarantee.

**Exercise 67.5.** Two methods have 10 baseline-only and 10 new-only successes on 100 paired tasks. What is their accuracy difference and what does the exact discordance test say?

*Solution.* Difference zero, and the two-sided binomial test on 20 discordances at probability one half has p-value one. Their failures can still differ in severity or subgroup distribution; equal total accuracy does not establish identical behavior.

**Exercise 67.6.** Give two controls for an activation-patching claim that one component carries the decisive fact.

*Solution.* Patch a matched unrelated fact or component to measure generic disruption, and repeat across held-out prompt families with a baseline preserving ordinary activation scale. Also test necessity by carefully targeted ablation and sufficiency by restoration where interpretable. None of these single tests alone proves a unique mechanism in every context.

## Fundamentals and follow-up

### Mechanistic hypotheses and controls

**Fundamentals.** A controlled intervention replaces one hidden activation with its value from a reference run. Which two outputs should you compare first?

**Follow-up.** After patching one location, target-class logit increases on the examples used to choose it. Propose a confirmatory experiment.

### Worked solutions

**Fundamentals.** Compare the original output and the output after intervention for the same input. Hold other conditions fixed so the measured change belongs to the defined intervention.

**Follow-up.** Lock the location, metric and patching procedure before evaluating an independent prompt family. Include matched controls such as patches at neighboring positions and from unrelated reference prompts. Report the paired distribution of output changes. A selective, replicated increase supports the causal role of that intervention on those examples, with scope limited to the tested perturbation.

## Further reading

- Charikar, Pabbaraju and Shiragur, "Quantifying the gain in weak-to-strong generalization" (NeurIPS 2024, arXiv:2405.15116); Lang, Sontag and Vijayaraghavan, "Theoretical analysis of weak-to-strong generalization" (2024, arXiv:2405.16043); Greenblatt, Shlegeris, Sachan and Roger, "AI control: improving safety despite intentional subversion" (2023, arXiv:2312.06942); Geiger et al., "Causal abstraction: a theoretical foundation for mechanistic interpretability" (arXiv:2301.04709); Korbak et al., "Chain of thought monitorability" (2025, arXiv:2507.11473); Baker et al., "Monitoring reasoning models for misbehavior and the risks of promoting obfuscation" (2025, arXiv:2503.11926). Chapters 59 (interpretability) and 94 (evaluation systems in the system-design book) treat the adjacent theory.
- Burns et al., [Weak-to-Strong Generalization](https://arxiv.org/abs/2312.09390), studies an experimental analogy to oversight with weak supervision. The mathematical noisy-label model here is a separate illustrative derivation, not their full training procedure.
- Greenblatt et al., [AI Control](https://arxiv.org/abs/2312.06942), evaluates bounded control protocols against intentional subversion. The synthetic audit population here is not a reproduction of that benchmark.
- Irving et al., [AI Safety via Debate](https://arxiv.org/abs/1805.00899) and Christiano et al., [Supervising Strong Learners by Amplifying Weak Experts](https://arxiv.org/abs/1810.08575), motivate oversight hypotheses that need empirical tests rather than assumed success.
- Turpin et al., [Language Models Don't Always Say What They Think](https://arxiv.org/abs/2305.04388), studies unfaithful explanations. Counterfactual interventions need the causal qualifications discussed above.
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374), develops the pass-at-$`k`$ estimator. Chapters 4, 37 and 62 develop paired inference, evaluation and research design.
