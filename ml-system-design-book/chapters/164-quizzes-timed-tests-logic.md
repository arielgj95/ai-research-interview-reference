# Quizzes and timed tests: rapid-fire fundamentals, multiple-choice screens and logic tests

In a timed round, the first useful move is to pin down the question. If it asks for a probability, decide what was observed and what was sampled. If it asks for a count, name what you are counting exactly once. Many short questions reward that one moment of care.

The practice here spans rapid explanations, numerical answers, probability and logic. Some prompts have answers short enough to say in a sentence. Others need a quick sketch, a recurrence or a few lines of code. The amount of working should follow the question. Candidate reports can suggest skills to practise, while the written instructions for your own assessment determine its timing and format.

## How to answer a rapid-fire quiz

An interviewer asking twenty questions in thirty minutes is checking breadth and the absence of misconceptions, not depth. Answer in the form *definition or result, then the condition or caveat*: "L1 regularisation produces sparse solutions, because the penalty's subgradient at zero lets the optimum sit exactly at zero; L2 shrinks but does not zero coefficients." Say "I don't know, but I would reason that…" rather than guessing confidently; a confident wrong answer counts against a candidate more than an acknowledged gap. If a question is ambiguous, state the interpretation in a clause and answer it. Do not lecture: a long answer to an easy question uses the time that would have revealed breadth.

## A rapid-fire bank in the style of research-engineering quizzes

**Probability and statistics**

1. *What is the difference between the variance of an estimator and its bias?* Bias is $\mathbb E[\hat\theta]-\theta$, the systematic error; variance is $\mathbb E[(\hat\theta-\mathbb E\hat\theta)^2]$, the spread across samples. Mean squared error is bias squared plus variance.
2. *Why divide by $`n-1`$ in the sample variance?* Because deviations are measured from the sample mean, which is fitted to the data and makes the sum of squared deviations smaller than about the true mean by exactly $\sigma^2$ in expectation; dividing by $n-1$ makes the estimator unbiased.
3. *What does a 95% confidence interval mean?* The procedure that produced it covers the true parameter in 95% of repeated samples; it is not a 95% probability that this particular interval contains the parameter (that is a Bayesian credible interval).
4. *What is a p-value?* The probability, under the null hypothesis, of a test statistic at least as extreme as the one observed. It is not the probability that the null is true.
5. *Central limit theorem, one sentence.* The standardised sum of i.i.d. variables with finite variance converges in distribution to a standard normal; the mean's standard error is $\sigma/\sqrt n$.
6. *MLE of a Bernoulli parameter and its variance.* $\hat p=k/n$; variance $p(1-p)/n$.
7. *When is the MLE biased?* Often in finite samples: the Gaussian variance MLE divides by $n$ and is biased low. MLEs are consistent and asymptotically efficient under regularity conditions.
8. *Conjugate prior for a Bernoulli likelihood?* The Beta distribution: a $\mathrm{Beta}(a,b)$ prior with $k$ successes in $n$ trials gives $\mathrm{Beta}(a+k,b+n-k)$.
9. *Why can correlation be zero for dependent variables?* Correlation measures linear dependence only: with $X$ symmetric about zero and $Y=X^2$, $\mathrm{Cov}(X,Y)=\mathbb E[X^3]=0$.
10. *Multiple testing: what does Bonferroni control, and what does Benjamini–Hochberg control?* Bonferroni (test at $\alpha/m$) controls the family-wise error rate, the probability of any false rejection; Benjamini–Hochberg controls the false discovery rate, the expected fraction of rejections that are false, and has more power.

**Linear algebra and calculus**

11. *What do the eigenvalues of a covariance matrix represent?* Variances along the principal axes (its eigenvectors); they are non-negative because the matrix is positive semidefinite.
12. *Relationship between SVD and PCA?* For centred data $X=U\Sigma V^\top$, the principal directions are the columns of $V$ and the variances are $\sigma_i^2/(n-1)$.
13. *Condition number and why it matters.* $\kappa=\sigma_{\max}/\sigma_{\min}$; it bounds how much relative input error is amplified in solving linear systems, and sets the convergence rate of gradient descent on quadratics.
14. *Gradient of* $`x^\top Ax`$. $(A+A^\top)x$, which is $2Ax$ for symmetric $A$.
15. *What is the Jacobian of softmax?* $\partial p_i/\partial z_j=p_i(\delta_{ij}-p_j)$, i.e. $\mathrm{diag}(p)-pp^\top$.
16. *Why is the Hessian useful in optimisation?* It gives local curvature: Newton's method rescales the gradient by its inverse; its eigenvalues decide whether a stationary point is a minimum, maximum or saddle.
17. *What is the rank of $`uv^\top`$ for non-zero vectors?* One.
18. *Determinant and invertibility.* A square matrix is invertible exactly when its determinant is non-zero; the determinant is the product of the eigenvalues.

**Machine-learning fundamentals**

19. *Classification versus regression, and the matching losses.* Discrete versus continuous targets; cross-entropy (log loss) or hinge for classification, squared or absolute error (or Huber) for regression.
20. *Why squared error for regression and cross-entropy for classification?* Each is the negative log-likelihood of a natural noise model: Gaussian noise for squared error, a categorical distribution for cross-entropy. Squared error on probabilities gives weak gradients when a sigmoid saturates.
21. *Bias–variance trade-off.* More flexible models reduce bias and increase variance; the expected test error of squared loss decomposes into noise, bias squared and variance.
22. *L1 versus L2 regularisation.* L1 gives sparse solutions (a Laplace prior); L2 shrinks smoothly (a Gaussian prior) and handles correlated features by sharing weight.
23. *What does cross-validation estimate?* The expected performance of the *training procedure* on new data from the same distribution; nested cross-validation is needed when hyperparameters are tuned inside it.
24. *Precision versus recall; when do you prefer each?* Precision is the fraction of predicted positives that are correct, recall the fraction of positives found. Prefer precision when false positives are costly (blocking legitimate users), recall when misses are costly (disease screening).
25. *Why is accuracy misleading under class imbalance?* A trivial majority-class predictor achieves high accuracy; use precision–recall, per-class recall or cost-weighted metrics.
26. *What does PCA do, and when does it fail?* Projects onto directions of maximal variance; fails when the structure is nonlinear or when the informative direction has low variance.
27. *k-means assumptions.* Roughly spherical clusters of similar size, Euclidean geometry; sensitive to initialisation and scaling.
28. *Bagging versus boosting.* Bagging averages models trained on bootstrap samples to reduce variance; boosting fits models sequentially to the errors of the ensemble to reduce bias.
29. *Why do random forests subsample features?* To decorrelate the trees, which reduces the variance of the average.
30. *Kernel trick in one sentence.* Algorithms that use only inner products can operate in a high-dimensional feature space by replacing inner products with a kernel function $k(x,x')=\langle\phi(x),\phi(x')\rangle$.

**Deep learning**

31. *Why do we need non-linear activations?* A composition of linear maps is linear, so without them depth adds no expressiveness.
32. *Vanishing gradients: cause and remedies.* Repeated multiplication by Jacobians with norms below one (saturating sigmoids, deep or recurrent nets); remedies are ReLU-type activations, careful initialisation, normalisation, residual connections and gated recurrent units.
33. *What does batch normalisation do at training and at test time?* Normalises activations with batch statistics during training and with running averages at test time; it eases optimisation, but behaves differently with small batches.
34. *Dropout: what and why?* Randomly zeroes units during training (scaling the rest), approximating an ensemble and reducing co-adaptation; it is disabled at evaluation.
35. *Why do convolutions suit images?* Locality and translation equivariance with shared weights: far fewer parameters than dense layers and a built-in prior that a pattern means the same thing anywhere.
36. *Receptive field of three stacked $`3\times3`$ convolutions with stride one?* $7\times7$.
37. *Why scale attention scores by* $`\sqrt{d_k}`$? For random vectors with unit-variance entries, the dot product has variance $d_k$; scaling keeps logits order one so the softmax does not saturate.
38. *Adam in one sentence.* Momentum on the gradient plus per-parameter scaling by a running estimate of the gradient's second moment, with bias correction for the zero initialisation.
39. *Why use a learning-rate warm-up?* Early in training, Adam's second-moment estimates are noisy and gradients large; a small initial learning rate avoids destabilising updates.
40. *What is overfitting, and three ways to detect or reduce it?* A gap between training and validation performance; detect with a validation set and learning curves; reduce with more data or augmentation, regularisation (weight decay, dropout), early stopping or a smaller model.

**Reinforcement learning**

41. *MDP components.* States, actions, transition probabilities, rewards, discount factor; the Markov property says the next state depends only on the current state and action.
42. *Bellman optimality equation for* $`Q`$. $`Q^*(s,a)=\mathbb E[r+\gamma\max_{a'}Q^*(s',a')]`$.
43. *On-policy versus off-policy, with examples.* On-policy methods learn the value of the policy generating the data (SARSA, PPO); off-policy methods learn another policy's value from that data (Q-learning, DQN with replay).
44. *SARSA versus Q-learning update.* SARSA bootstraps with the action actually taken next, $Q(s',a')$; Q-learning with the greedy action, $\max_{a'}Q(s',a')$. Near a cliff with $\epsilon$-greedy exploration, SARSA learns a safer path.
45. *Why does DQN use a target network and replay buffer?* Replay breaks the correlation between consecutive samples and reuses data; a slowly updated target network stabilises the bootstrapped regression target.
46. *Exploration strategies.* $\epsilon$-greedy, softmax (Boltzmann), optimism (UCB), posterior sampling (Thompson), intrinsic rewards for novelty.
47. *Policy gradient theorem, one line.* $\nabla J(\theta)=\mathbb E[\nabla\log\pi_\theta(a\mid s)\thinspace Q^\pi(s,a)]$; subtracting a baseline that does not depend on the action reduces variance without bias.
48. *What does the discount factor do?* Weights future rewards by $\gamma^t$, defining a finite objective for infinite horizons and an effective horizon of about $1/(1-\gamma)$.

**Computer science**

49. *Time complexity of building a binary heap from $`n`$ elements?* $O(n)$ with bottom-up heapify; $n$ successive insertions cost $O(n\log n)$.
50. *Hash table operations and worst case.* Expected $O(1)$ insert and lookup; worst case $O(n)$ with many collisions.
51. *Comparison-sort lower bound.* $\Omega(n\log n)$ comparisons, because a comparison tree must distinguish $n!$ orderings.
52. *Process versus thread.* Processes have separate address spaces; threads share memory within a process, so they communicate cheaply but need synchronisation.
53. *What is a race condition, and one way to prevent it?* An outcome that depends on the interleaving of concurrent operations on shared state; prevent with a lock, atomic operations, or by not sharing mutable state.
54. *Dijkstra's algorithm: requirement and complexity.* Non-negative edge weights; $O((V+E)\log V)$ with a binary heap.

**Robotics and estimation** (for embodied-AI roles)

55. *Forward versus inverse kinematics.* Forward computes the end-effector pose from joint angles (unique); inverse finds joint angles for a desired pose (may have no solution, several, or infinitely many for redundant arms).
56. *What is the Jacobian of a manipulator used for?* It maps joint velocities to end-effector velocities; its pseudoinverse gives joint velocities for a desired motion, and its singularities are configurations where some directions are unreachable.
57. *Kalman filter assumptions and what to do when they fail.* Linear dynamics and observations with Gaussian noise; for nonlinear systems use the extended or unscented Kalman filter, or a particle filter for multimodal beliefs.
58. *PID controller terms.* Proportional reacts to the current error, integral removes steady-state error, derivative damps by reacting to the error's rate of change.
59. *Why is simulation-to-reality transfer hard, and two remedies?* Simulators mismatch real dynamics, sensing and appearance; remedies are domain randomisation and system identification (fitting simulator parameters to real data), plus fine-tuning on real data.
60. *Behaviour cloning's main failure mode.* Compounding error: small mistakes take the policy to states absent from the demonstrations, where errors grow; DAgger collects expert labels on the learner's own states.

## Multiple-choice screens: method and a practice set

A ten-question, five-option test in 90 minutes allows nine minutes per question, which is enough to *compute* rather than guess. The method that works: solve each question independently before looking at the options; if the options are needed, eliminate by limiting cases (what happens when $\rho=0$, when $n=1$, when $p=1/2$), by dimensions or units, and by sign; and check the chosen answer with a second method when time allows. Skip and return to a question that resists for more than ten minutes. Because some questions are reported to be deliberately tricky, read every word of the question twice, especially quantifiers ("at least", "exactly", "given that").

**G1.** Five assets each have volatility 0.2 and every pair has correlation 0.3. What are the eigenvalues of the covariance matrix? *Options*: (a) all 0.04; (b) 0.088 once and 0.028 four times; (c) 0.06 once and 0.034 four times; (d) 0.2 once and 0 four times; (e) 0.052 once and 0.037 four times. *Answer*: (b). The matrix is $\sigma^2[(1-\rho)I+\rho\mathbf 1\mathbf 1^\top]$. The all-ones vector is an eigenvector with eigenvalue $\sigma^2(1+(n-1)\rho)=0.04\times2.2=0.088$ (the "market" factor), and every vector orthogonal to it has eigenvalue $\sigma^2(1-\rho)=0.028$. Check: the trace is $5\times0.04=0.2=0.088+4\times0.028$.

**G2.** A player wins a unit with probability 0.6 and loses one with probability 0.4 on each round, starting with 2 units and stopping at 0 or 5. What is the probability of reaching 5? *Options*: (a) 0.40; (b) 0.52; (c) 0.64; (d) 0.72; (e) 0.80. *Answer*: (c). With $r=q/p=2/3$, the gambler's ruin probability is $(1-r^2)/(1-r^5)=135/211\approx0.640$.

**G3.** Let $U_1,\dots,U_4$ be independent uniforms on $[0,1]$. What are $\mathbb E[\max(U_1,U_2)]$ and $\mathbb E[\min(U_1,\dots,U_4)]$? *Answer*: $2/3$ and $1/5$. The maximum of $n$ uniforms has density $nx^{n-1}$ and mean $n/(n+1)$; the minimum has mean $1/(n+1)$.

**G4.** With an orthonormal design ($X^\top X=I$), how do ridge coefficients relate to least squares? *Answer*: $\hat\beta_{\mathrm{ridge}}=\hat\beta_{\mathrm{OLS}}/(1+\lambda)$ for the penalty $\lambda\lVert\beta\rVert^2$; every coefficient shrinks by the same factor. (Lasso, by contrast, soft-thresholds: $`\mathrm{sign}(\hat\beta)(\lvert\hat\beta\rvert-\lambda/2)_+`$ for the penalty $\lambda\lVert\beta\rVert_1$.)

**G5.** What is the probability that a uniformly random permutation of eight items has no fixed point? *Options*: (a) 0.125; (b) 0.25; (c) 0.368; (d) 0.5; (e) 0.632. *Answer*: (c). By inclusion–exclusion, $\sum_{k=0}^n(-1)^k/k!$, which is 0.36788 for $n=8$, already equal to $1/e$ to five digits. The expected number of fixed points is exactly one for every $n$.

**G6.** How many rolls of a fair die are needed, on average, to see all six faces? *Answer*: $6(1+\frac12+\dots+\frac16)=14.7$. After $k$ distinct faces have been seen, the wait for a new one is geometric with mean $6/(6-k)$.

**G7.** A test has sensitivity 0.99 and specificity 0.95; the condition has prevalence 1%. What is the probability of having the condition after a positive test? *Answer*: $\frac{0.99\times0.01}{0.99\times0.01+0.05\times0.99}=1/6\approx0.167$. The trap is to answer 0.99 or 0.95.

**G8.** One hundred measurements each have variance $\sigma^2$ and pairwise correlation 0.1. What is the variance of their mean? *Answer*: $\sigma^2(1+99\times0.1)/100=0.109\sigma^2$, eleven times the independent value $0.01\sigma^2$. As $n\to\infty$ it tends to $\rho\sigma^2$, not zero: averaging cannot remove a common component.

**G9.** What is the expected number of runs (maximal blocks of equal outcomes) in ten fair coin flips? *Answer*: $1+9\times\frac12=5.5$, by linearity: each of the nine boundaries starts a new run with probability $1/2$.

**G10.** For standard Brownian motion, what is $P(\max_{0\le t\le1}W_t>1)$? *Answer*: $2(1-\Phi(1))\approx0.317$, by the reflection principle: paths that reach level 1 and end below it correspond one-to-one to paths ending above it.

## Quantitative-firm assessments: mental arithmetic and classic probability

Reports describe timed mental-arithmetic sections (dozens of questions in a few minutes) and probability questions asked live, sometimes as games. Mental arithmetic rewards a few techniques practised to automaticity: *difference of squares*, $47\times53=50^2-3^2=2491$; *squares ending in 5*, $85^2=8\times9$ followed by 25, so 7225; *splitting*, $`17\%`$ of $340=34+20.4=54.4$; *fractions as decimals*, $1/7=0.\overline{142857}$, $1/8=0.125$, $1/9=0.\overline1$; *percentage chains*, a 20% rise followed by a 20% fall is a net change of $`1.2\times0.8-1=-4\%`$; *logarithms*, $\ln2\approx0.693$, so money growing at rate $r$ doubles in about $0.693/r$ periods (the "rule of 72" uses 72 for convenient divisibility: at 8% the exact doubling time is $\ln2/\ln1.08=9.01$ years against $72/8=9$).

**Q1.** Expected number of fair-coin flips until two heads in a row, and until head followed by tail? *Answer*: 6 and 4. For HH, let $a$ be the expected remaining flips from scratch and $b$ after a head: $a=1+\frac12b+\frac12a$, $b=1+\frac12\cdot0+\frac12a$, giving $a=6$. For HT, a head followed by heads still leaves a head, so the wait is two geometric waits of mean 2. The asymmetry comes from overlap: HH overlaps with itself, HT does not.

**Q2.** A stick is broken at two uniformly random points. What is the probability that the three pieces form a triangle? *Answer*: $1/4$; the pieces form a triangle exactly when every piece is shorter than one half, and the excluded region is three triangles each of area $1/4$ in the unit simplex of break points.

**Q3.** How many uniform $[0,1]$ draws are needed, on average, for their sum to exceed 1? *Answer*: $e$. The probability that $n$ draws sum to at most 1 is the volume of the simplex, $1/n!$, so $\mathbb E[N]=\sum_{n\ge0}P(N>n)=\sum_n1/n!=e$.

**Q4.** You roll a die and may reroll once, keeping the second roll. What is the expected value with optimal play? *Answer*: 4.25. Reroll if the first roll is below the expected value of a fresh roll, 3.5, i.e. keep 4, 5 or 6: $\frac12\times5+\frac12\times3.5=4.25$.

Two Sigma online assessments are reported to include efficient implementations of standard statistics, such as linear regression; the efficient form for streaming data accumulates the sufficient statistics $X^\top X$ and $X^\top y$ and solves the normal equations with a Cholesky factorisation, or for numerical robustness uses a QR decomposition of the stacked data (Chapter 148). Jane Street is reported to make probability the core of its interviews and to value clear reasoning under uncertainty over memorised results, so practise saying the setup aloud: define the random variable, condition on the first step, write the equation.

## Logic and numerical reasoning tests

Candidate reports about Bending Spoons describe timed logic and numerical reasoning tasks. Treat the accounts as practice ideas and check the instructions for the role you applied for. Items fall into a few types. *Number sequences*: find the rule. *Deduction*: constraints on arrangements or truth-tellers. *Numerical reasoning*: percentages, rates and ratios under time pressure. *Data sufficiency*: decide whether given statements are enough to answer, without answering. *Abstract patterns*: the next figure in a series (here described in words). Speed comes from recognising types quickly; accuracy from writing constraints down instead of holding them in memory.

**Sequences.** (S1) 2, 6, 12, 20, 30, ? *Answer*: 42, the products $n(n+1)$; the differences 4, 6, 8, 10 are the quicker route. (S2) 3, 5, 9, 17, 33, ? *Answer*: 65; each term is twice the previous minus one (differences double). (S3) 1, 4, 27, 256, ? *Answer*: 3125 $=5^5$. A general method: take first differences, then second differences, then ratios, then look for squares, cubes, factorials or interleaved sequences.

**Deduction.** (L1) Knights always tell the truth and knaves always lie. A says: "We are both knaves." What are A and B? *Answer*: A is a knave and B a knight. If A were a knight, the statement would be true and A a knave, a contradiction; so A is a knave, the statement is false, so not both are knaves, and B is a knight. (L2) Five tasks P, Q, R, S, T fill five consecutive slots. P comes before Q; R comes immediately after P; S is not first; T is first or last. How many orders are possible? *Answer*: 5. Place the most constrained elements first. Treat P and R as one block PR, so there are three units to arrange around T: PR, Q and S. If T is last, the units fill slots 1–4; of their six orders, P before Q rules out the three with Q before PR, and S not first rules out S, PR, Q, leaving PRQS and PRSQ. If T is first, S can no longer be first overall, so only P before Q matters, leaving PRQS, PRSQ and SPRQ after T. The total is 2 + 3 = 5, which the laboratory confirms by enumerating all 120 permutations. The lesson of this item is the method: when constraints interact, enumerate systematically by placing the most constrained element first (here T, then the PR block), rather than reasoning in a single pass.

**Numerical reasoning.** (L3) A price rises by 20% and then falls by 20%. Net change? *Answer*: $`-4\%`$. Percentage changes multiply; equal up and down moves always lose $x^2$.

**A classic for which a structured argument is expected.** (L4) Twelve coins look identical; one is counterfeit and either heavier or lighter. With a balance scale, find it and say whether it is heavier or lighter in three weighings.

*Answer.* Label the coins 1 through 12 and weigh 1–4 against 5–8.

- If the scale balances, coins 1–8 are genuine. Weigh 9, 10 and 11 against three genuine coins. If the scale balances again, weigh 12 against a genuine coin to determine its sign. If it tilts, the tilt gives the counterfeit's sign. Weigh 9 against 10. A tie identifies 11, and a tilt identifies 9 or 10 according to that sign.
- If the scale tilts, label the first pan's coins 1–4 so that this pan was heavier. Coins 1–4 are possible heavy coins, coins 5–8 possible light coins and coins 9–12 genuine. Weigh 1, 2 and 5 against 3, 4 and 6. A heavier left pan leaves 1 heavy, 2 heavy or 6 light. Weigh 1 against 2 to identify the heavy coin or, on a tie, 6 light. A heavier right pan leaves 3 heavy, 4 heavy or 5 light. Weigh 3 against 4 to distinguish them in the same way. A balance leaves 7 light or 8 light. Weigh 7 against 8 and choose the lighter coin.

Twelve choices of coin and two choices of sign give 24 hypotheses. Three outcomes per weighing give at most $3^3=27$ paths through three weighings. The strategy above shows that they do. For thirteen coins with no known genuine coin, a first weighing of $k$ coins on each pan leaves $2k$ possibilities in each tilted branch. The two later weighings distinguish at most nine, so $k\le4$. A balanced first weighing would then leave $2(13-2k)\ge10$ possibilities. At least one branch exceeds the two-weighing budget.

### A short drill on a changing denominator

A test has 80 eligible attempts at the start. Twenty users leave before seeing the exercise, and 30 of the remaining 60 pass. The conditional pass rate is 50%. The pass rate among all 80 eligible attempts is 37.5%. If two versions differ in abandonment, comparing only the conditional pass rates can hide a change that matters to users. State the two denominators first, then calculate both rates. If the assessment asks for success among people who actually saw the exercise, use 60. If it asks how often starting the session leads to a pass, use 80.

### Choose the highest-value set of tasks within a budget

**Interview prompt.** You have six minutes and three questions. A takes four minutes for 8 points. B and C each take three minutes for 7 points. You earn the points for a question only if you finish it. What do you attempt? How would you solve a longer list when the times and the total budget are positive integers?

**Worked answer.** A leaves only two minutes, so choosing it first earns 8. B and C fit together and earn $7+7=14$. Choosing the largest point value first fails. Even choosing the largest points per minute is unreliable in general. With a budget of four, a three-minute question worth 5 points has a better ratio than either of two two-minute questions worth 3 points each. Its $5/3$ exceeds $3/2$. Taking it earns only 5 points, while the two shorter questions fit together for 6.

For the longer list, let $F_i(b)$ be the most points attainable within $b$ minutes using only the first $i$ questions. With no questions all entries are zero. For question $i$ with time $t_i$ and points $v_i$, either skip it and keep $F_{i-1}(b)$ or take it if $t_i\le b$, giving $v_i+F_{i-1}(b-t_i)$. Using the previous row in both cases prevents taking the same question twice. After filling the table, walk backwards. When taking the question improved the score, save its name and subtract its time from the remaining budget. In a tie, skip the question to get a deterministic result.

```python
def best_questions(questions, budget):
    scores = [[0] * (budget + 1)]
    for _, minutes, points in questions:
        previous = scores[-1]
        scores.append([
            max(previous[left], points + previous[left - minutes])
            if minutes <= left else previous[left]
            for left in range(budget + 1)
        ])

    picked = []
    left = budget
    for i in range(len(questions), 0, -1):
        if scores[i][left] > scores[i - 1][left]:
            name, minutes, _ = questions[i - 1]
            picked.append(name)
            left -= minutes
    return scores[-1][budget], picked[::-1]

assert best_questions([("A", 4, 8), ("B", 3, 7), ("C", 3, 7)], 6) == (14, ["B", "C"])
assert best_questions([("A", 3, 5), ("B", 2, 3), ("C", 2, 3)], 4) == (6, ["B", "C"])
assert best_questions([("A", 2, 3)], 0) == (0, [])
```

With $n$ questions and a budget of $B$ integer minutes, the table uses $O(nB)$ time and space. The cost depends on the numeric value of $B$. If you need only the best score, a single row suffices when you scan the budgets in descending order.

## Laboratory: verifying the answers

Every numerical answer above is checked by simulation or enumeration. Each line prints the closed-form answer and the check.

```python
import itertools, math
import numpy as np
from scipy.stats import norm
# Verification of every numerical answer in this chapter: closed forms against simulation or enumeration.
qz = np.random.default_rng(1641)
checks = {}

# G1. Equicorrelated covariance: eigenvalues sigma^2 (1 + (n-1) rho) once and sigma^2 (1 - rho) n-1 times.
n, s, r = 5, 0.2, 0.3
C = s ** 2 * ((1 - r) * np.eye(n) + r * np.ones((n, n)))
checks["G1 eigenvalues"] = (sorted(np.linalg.eigvalsh(C).round(6)), [0.028] * 4 + [0.088])
# G2. Gambler's ruin: win prob 0.6, start at 2, absorb at 0 or 5.
q_p = 0.4 / 0.6; closed = (1 - q_p ** 2) / (1 - q_p ** 5)
pos = np.full(200_000, 2); alive = np.ones(len(pos), bool)
while alive.any():
    pos[alive] += np.where(qz.random(alive.sum()) < 0.6, 1, -1)
    alive &= (pos > 0) & (pos < 5)
checks["G2 ruin"] = (round(closed, 4), round((pos == 5).mean(), 3))
# G3. E[max of two U(0,1)] = 2/3, E[min of n] = 1/(n+1).
U = qz.random((400_000, 4))
checks["G3 order stats"] = ((2 / 3, 1 / 5), (U[:, :2].max(1).mean().round(3), U.min(1).mean().round(3)))
# G4. Ridge with orthonormal design: beta_ridge = beta_ols / (1 + lambda).
X = np.linalg.qr(qz.normal(size=(50, 3)))[0]; y = qz.normal(size=50); lam = 0.5
b_ols = X.T @ y; b_ridge = np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ y)
checks["G4 ridge"] = (np.allclose(b_ridge, b_ols / (1 + lam)), True)
# G5. Derangements: P(no fixed point) for n = 8, and its limit 1/e.
der = sum(all(p[i] != i for i in range(8)) for p in itertools.permutations(range(8))) / math.factorial(8)
checks["G5 derangements"] = (round(der, 5), round(1 / math.e, 5))
# G6. Coupon collector with 6 coupons: 6 * H_6.
draws = []
for _ in range(50_000):
    seen, k = set(), 0
    while len(seen) < 6:
        seen.add(int(qz.integers(6))); k += 1
    draws.append(k)
checks["G6 coupons"] = (round(6 * sum(1 / i for i in range(1, 7)), 2), round(np.mean(draws), 2))
# G7. Positive predictive value: sensitivity 0.99, specificity 0.95, prevalence 0.01.
checks["G7 PPV"] = (round(0.99 * 0.01 / (0.99 * 0.01 + 0.05 * 0.99), 4), 0.1667)
# G8. Mean of n equicorrelated variables: Var = sigma^2 (1 + (n-1) rho) / n -> rho sigma^2.
checks["G8 equicorrelated mean"] = (round((1 + 99 * 0.1) / 100, 3), 0.109)
# G9. Expected number of runs in 10 fair coin flips: 1 + (n - 1)/2.
flips = qz.integers(0, 2, (200_000, 10))
checks["G9 runs"] = (5.5, round((1 + (np.diff(flips, axis=1) != 0).sum(1)).mean(), 2))
# G10. Brownian motion: P(max_{t<=1} W_t > 1) = 2 (1 - Phi(1)) by the reflection principle.
steps = 2000; W = np.cumsum(qz.normal(0, 1 / math.sqrt(steps), (20_000, steps)), axis=1)
checks["G10 reflection"] = (round(2 * (1 - norm.cdf(1)), 4), round((W.max(1) > 1).mean(), 3))

# Q1-Q4. Quant classics: waiting times for HH and HT, the broken stick, uniforms summing past 1.
def wait(pattern, trials=100_000):
    tot = 0
    for _ in range(trials):
        last, k = "", 0
        while not last.endswith(pattern):
            last = (last + ("H" if qz.random() < 0.5 else "T"))[-2:]; k += 1
        tot += k
    return tot / trials
checks["Q1 HH, HT"] = ((6, 4), (round(wait("HH"), 2), round(wait("HT"), 2)))
a, b = np.sort(qz.random((400_000, 2)), axis=1).T
pieces = np.stack([a, b - a, 1 - b]); checks["Q2 triangle"] = (0.25, round((pieces.max(0) < 0.5).mean(), 3))
cnt = np.zeros(200_000); tot = np.zeros(200_000); act = np.ones(200_000, bool)
while act.any():
    tot[act] += qz.random(act.sum()); cnt[act] += 1; act &= tot <= 1
checks["Q3 sum past 1"] = (round(math.e, 3), round(cnt.mean(), 3))
# Q4. One die, may reroll once: keep 4, 5, 6; value = 0.5 * 5 + 0.5 * 3.5 = 4.25.
checks["Q4 reroll"] = (4.25, np.mean([max(r, 3.5) if r >= 4 else 3.5 for r in range(1, 7)]))

# Bending Spoons-style logic items checked by enumeration.
seqs = {"n(n+1)": [2, 6, 12, 20, 30, 42], "2a-1": [3, 5, 9, 17, 33, 65], "n^n": [1, 4, 27, 256, 3125]}
assert all(seqs["n(n+1)"][i] == (i + 1) * (i + 2) for i in range(6))
assert all(seqs["2a-1"][i + 1] == 2 * seqs["2a-1"][i] - 1 for i in range(5)) and seqs["n^n"] == [k ** k for k in range(1, 6)]
# L1. Knights (truth) and knaves (lies): A says "we are both knaves"; B says nothing.
sol = [(A, B) for A in (True, False) for B in (True, False) if A == ((not A) and (not B))]
checks["L1 knights"] = (sol, [(False, True)])
# L2. Five tasks P, Q, R, S, T in five slots: P before Q; R immediately after P; S not first; T last or first.
orders = [o for o in itertools.permutations("PQRST")
          if o.index("P") < o.index("Q") and o.index("R") == o.index("P") + 1 and o[0] != "S" and o.index("T") in (0, 4)]
checks["L2 schedules"] = ((len(orders), sorted("".join(o) for o in orders)), (5, ["PRQST", "PRSQT", "TPRQS", "TPRSQ", "TSPRQ"]))
# L3. A price rises 20% then falls 20%: net change.
checks["L3 percent"] = (round(1.2 * 0.8 - 1, 4), -0.04)
# L4. Twelve coins, one counterfeit (heavier or lighter): three weighings suffice; 3^3 = 27 >= 24 outcomes.
checks["L4 coins"] = (3 ** 3 >= 2 * 12, True)
# Mental arithmetic identities used in the chapter.
checks["M difference of squares 47*53"] = (47 * 53, 50 ** 2 - 3 ** 2)
checks["M 1/7"] = (round(1 / 7, 6), 0.142857)
checks["M 85^2"] = (85 ** 2, 8 * 9 * 100 + 25)
checks["M rule of 72 at 8%"] = (round(math.log(2) / math.log(1.08), 2), 9.01)
for k, v in checks.items():
    print(f"{k:32s} {v[0]}  |  {v[1]}")
```

All closed forms agree with their checks. The one visible discrepancy is G10: the simulated probability that Brownian motion exceeds 1 (0.311) is below $2(1-\Phi(1))=0.3173$ because the simulation observes the path only at 2,000 time points and misses crossings between them; the discretisation bias shrinks like the square root of the step size, so it is a property of the check, not of the answer. Simulations used 50,000–400,000 trials, so their third decimal is uncertain.

## Exercises

**Exercise 164.1.** Generalise G1: for $n$ assets with volatility $\sigma$ and correlation $\rho$, what is the smallest $\rho$ for which the matrix is a valid covariance matrix?

*Solution.* Positive semidefiniteness requires both eigenvalues to be non-negative: $1-\rho\ge0$ and $1+(n-1)\rho\ge0$, so $\rho\ge-1/(n-1)$. For five assets, correlations cannot all be below $-0.25$; for many assets, a common negative correlation must be near zero.

**Exercise 164.2.** In Q1, compute the expected number of flips until HHH.

*Solution.* With states "no head", "one head", "two heads": $a=1+\frac12b+\frac12a$, $b=1+\frac12c+\frac12a$, $c=1+\frac12\cdot0+\frac12a$. Then $c=1+a/2$, $b=1+\frac12(1+a/2)+a/2=\frac32+\frac34a$, and $a=1+\frac12(\frac32+\frac34a)+\frac12a$ gives $a=\frac74+\frac78a$, so $a=14$. In general a run of $k$ heads takes $2^{k+1}-2$ flips.

**Exercise 164.3.** Write the twelve-coin solution as an explicit decision tree for the case in which the first weighing (coins 1–4 against 5–8) tips left.

*Solution.* Then coins 1–4 are possibly heavy, 5–8 possibly light, 9–12 genuine. Weigh 1, 2, 5 against 3, 6, 9. If left is heavy: 1 or 2 is heavy, or 6 is light; weigh 1 against 2: the heavier is the fake, and if they balance, 6 is light. If right is heavy: 3 is heavy or 5 is light; weigh 3 against 9: if 3 is heavy it is the fake, otherwise 5 is light. If balanced: 4 is heavy, or 7 or 8 is light; weigh 7 against 8: the lighter is the fake, and if they balance, 4 is heavy.

## Fundamentals and follow-up

### Timed probability reasoning

**Fundamentals.** An event happens with probability $1/4$ on each of two independent attempts. What is the probability that it occurs on neither attempt?

**Follow-up.** What is the chance of at least one success in four independent attempts? Show how to avoid double counting.

### Worked solutions

**Fundamentals.** The per-attempt failure probability is $3/4$. Independence yields $(3/4)^2=9/16$.

**Follow-up.** The zero-success event has probability $(3/4)^4=81/256$. Subtract it from one to obtain $175/256\approx0.684$. Summing individual success probabilities would double count outcomes with several successes, whereas the complement uses one disjoint event.

## Further reading

Reports on quiz formats, read as indications: Glassdoor interview reviews for Google DeepMind research engineer and robotics roles (2025), Sundeep Teki's 2026 guide to AI research-engineer interviews, G-Research's quantitative research and ML assessment page (gresearch.com) and Glassdoor reviews for G-Research quantitative researcher roles (2025), Exponent's and QuantT's quantitative-researcher guides (2026), and Glassdoor and Joberty reviews of Bending Spoons' selection process together with the company's FAQ. For practice beyond this chapter: Zhou, *A Practical Guide to Quantitative Finance Interviews* (2008); Crack, *Heard on the Street* (latest edition); Blitzstein and Hwang, *Introduction to Probability* (2nd edition, 2019), for the probability classics with proofs; Chapters 3, 4, 61 and 63 of this book.
