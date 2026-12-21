# Preference optimization, reasoning RL, and post-training evaluation

For one prompt, suppose two answers are available and a reviewer prefers the first. Direct preference optimization uses that comparison to train a language model. The same setup does not tell us whether either answer is correct on its own. For tasks with reliable checks, such as a known numeric answer, we can instead sample solutions and reward the ones that pass. Both methods convert a signal about an entire response into training updates. To interpret the results, we need to see what the signal actually measures.

## Direct preference optimization

### Derivation

Fix a prompt $x$ and a set of possible responses $y$. Let $r(x,y)$ be a reward for a response and let $q(y)=\pi_{\mathrm{ref}}(y\mid x)$ be a frozen reference policy. Choose $\beta>0$ to set the cost of moving away from that policy. For a candidate policy $p(y)$ on the reference support, the regularized objective is

```math
J(p)=\sum_y p(y)r(x,y)-\beta\sum_y p(y)\log\frac{p(y)}{q(y)}.
```

Define $Z(x)=\sum_y q(y)e^{r(x,y)/\beta}$ and assume it is finite and positive. The distribution $`p^*(y)=q(y)e^{r(x,y)/\beta}/Z(x)`$ sums to one. Its log ratio to the reference is $r(x,y)/\beta-\log Z(x)$. Substituting this expression back into the objective gives

```math
\begin{aligned}
J(p)
&=\beta\sum_y p(y)\left(\log\frac{p^*(y)}{q(y)}+\log Z(x)-\log\frac{p(y)}{q(y)}\right)\\
&=\beta\log Z(x)-\beta D_{\mathrm{KL}}(p\Vert p^*).
\end{aligned}
```

The KL is nonnegative and vanishes at $`p=p^*`$, which proves that $`p^*`$ maximizes the objective. Rearranging the same relationship gives $`r(x,y)=\beta\log[p^*(y)/q(y)]+\beta\log Z(x)`$. The final term depends on $x$ and is the same for every response to that prompt.

For a preference pair, let $y_w$ be the response the reviewer chose and $y_l$ be the response they rejected. The Bradley–Terry model assigns probability $\sigma(r(x,y_w)-r(x,y_l))$ to that outcome, where $\sigma(z)=1/(1+e^{-z})$. Since the two responses share a prompt, the $\beta\log Z(x)$ term cancels in the reward difference. Replace the unknown optimal policy by the model $\pi_\theta$ and fit by minimizing the negative log-probability of the observed preferences. Define the margin

```math
\Delta_\theta=\beta\left[
 \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
```

Then the direct preference optimization loss is $\mathcal L_{\mathrm{DPO}}=\mathbb E[-\log\sigma(\Delta_\theta)]$. This is the loss of Rafailov et al. (2023). The derivation assumes the compared responses have positive reference and policy probabilities so the log ratios are finite. The loss is based on a model of comparisons, which is an assumption about the feedback rather than a guarantee that a finite data set identifies the right policy.

**Worked example.** The reference assigns probabilities $0.4$ and $0.2$ to the chosen and rejected answers, with the remaining $0.4$ on other answers. A new policy assigns them $0.3$ and $0.1$. Use $\beta=1$. The margin is $\log(0.3/0.4)-\log(0.1/0.2)=\log 1.5$. The modeled probability of the observed preference is $1/(1+1/1.5)=0.6$ and the loss is $-\log 0.6$. The initial policy equal to the reference has margin zero and loss $-\log 0.5$. In this example the loss falls even though the chosen answer's probability also falls. The rejected answer lost a larger fraction of its initial probability.

### The gradient

For one preference pair, write its loss as $\log(1+e^{-\Delta_\theta})$. Its derivative with respect to the margin is $-e^{-\Delta_\theta}/(1+e^{-\Delta_\theta})=-\sigma(-\Delta_\theta)$. The frozen reference has no parameter derivative, so the average gradient is

```math
\nabla_\theta\mathcal L_{\mathrm{DPO}}
=-\beta\,\mathbb E\left[\sigma(-\Delta_\theta)
\left(\nabla_\theta\log\pi_\theta(y_w\mid x)-
      \nabla_\theta\log\pi_\theta(y_l\mid x)\right)\right].
```

The factor $\sigma(-\Delta_\theta)$ is the modeled probability of the opposite preference. It becomes small for pairs the model already ranks with a large positive margin. The gradient pushes the chosen and rejected log probabilities in opposite directions if they are treated as independent variables. In a neural network they share parameters and the probabilities must sum to one, so only the change in the margin is directly rewarded.

### Practical details

**Sequence log-probabilities.** $\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid x,y_{< t})$ summed over response tokens only, including the end-of-sequence token; prompt tokens must not enter. Summing makes long responses' log-probabilities large in magnitude; DPO's implicit reward is a sum over tokens, which creates a length bias (longer chosen responses are easier to separate). Averaging per token (as SimPO does) removes the bias but changes the objective. Logs of tiny sequence probabilities are stable to compute as sums of log-softmax values; compute the margin in float32. Tokens shared by the chosen and rejected responses (for example a common prefix) contribute equally to both log-ratios and cancel in the margin, a useful unit test. Truncating one response of a pair but not the other, or applying different chat templates or end-token conventions to them, biases the margin.

**Reference log-probabilities** can be precomputed once per pair, since the reference is frozen, which halves the forward passes during training. This is invalid if the data, template, or truncation change, or if the reference must be quantized differently later. With LoRA, the reference is the base model with adapters disabled, so no second copy is needed.

**DPO does not guarantee that the chosen likelihood rises.** The loss depends only on the margin, so it can be minimized by pushing both log-probabilities down, the rejected faster. Empirically, chosen log-probabilities often decrease during DPO, probability mass moves to responses outside the dataset, and with similar chosen and rejected responses (many shared tokens) the gradient can lower the likelihood of good tokens. Adding an SFT term on chosen responses (as in RPO) counteracts this. A rejected answer may contain many good tokens; DPO penalizes the whole sequence, a credit-assignment limitation of sequence-level supervision with token-level parameter gradients.

**DPO is offline.** It optimizes on a fixed dataset of pairs, typically generated by other models or an earlier policy. It receives no on-policy correction: if the policy moves toward responses unlike any in the data, nothing evaluates them. Online or iterative DPO samples new responses from the current policy, labels them with a reward model or judge, and continues training, recovering much of the benefit of on-policy RL. The quality of pair construction (on-policy responses, informative contrasts, accurate labels) determines DPO's results more than its hyperparameters.

**Overfitting and validation.** With deterministic preferences, the loss can be driven to zero by making margins arbitrarily large, pushing the policy far from the reference regardless of $\beta$ (Azar et al., 2023). Track validation preference accuracy of the implicit reward, the average margin, the chosen and rejected log-probabilities, and generation quality; a decreasing loss with worsening generations is a known pattern. Examining the reference margin $\log\frac{\pi_{\text{ref}}(y_w)}{\pi_{\text{ref}}(y_l)}$ can reveal mislabelled or degenerate pairs. Label noise can be handled with conservative DPO (label smoothing in the logistic loss).

**Starting point.** DPO is usually applied to an SFT model, which also serves as the reference; starting from a base model gives a poor reference and poorly formatted outputs.

### Variants

**IPO** (Azar et al., 2023) replaces the logistic loss with a squared loss that targets a finite margin, $\big(\Delta/\beta-\frac{1}{2\tau}\big)^2$ in its notation, preventing margins from growing without bound on deterministic preferences.

**KTO** (Ethayarajh et al., 2024) uses unpaired binary feedback (each response labelled desirable or undesirable), inspired by prospect theory: it compares each response's implicit reward with a reference point estimated from the KL between policy and reference. Unpaired feedback (thumbs up or down) is far more abundant than paired comparisons.

**ORPO** (Hong et al., 2024) combines SFT with an odds-ratio penalty in one stage and needs no reference model. **SimPO** (Meng et al., 2024) uses the length-normalized average log-probability as the implicit reward with a target margin and no reference model, saving the reference forward pass. Reference-free methods trade the reference's regularization (useful with noisy preferences) for simplicity; without a reference, nothing anchors absolute likelihoods.

| Method | Needs reward model | Needs reference | On-policy sampling | Data |
|---|---|---|---|---|
| SFT | no | no | no | demonstrations |
| RLHF (PPO) | yes | yes | yes | prompts + preferences |
| DPO / IPO | no | yes | no (offline) | preference pairs |
| KTO | no | yes | no | unpaired good/bad labels |
| ORPO / SimPO | no | no | no | preference pairs |
| GRPO with verifier | no (verifier) | optional KL | yes | prompts with checkable answers |

## Reasoning and verifiable rewards

### Why reasoning RL is different

For tasks with checkable answers, mathematics with a known final answer, code with unit tests, formal proofs with a checker, the reward can be computed by a program rather than learned from preferences. Verifiable rewards can be harder to exploit than learned preference scores when the checker is reliable, and reward checked outcomes rather than plausibility. Obtaining diverse valid tasks and reliable checkers remains a constraint. They are not perfect objectives. Answer extraction can be fooled (outputting several answers, or formatting that the checker parses favourably), tests can be incomplete (code passing weak tests), and a correct final answer can follow invalid reasoning. Rewards must match the deployment metric, and verifiers must be hardened against the policy's search for loopholes.

### Outcome and process supervision

An outcome reward scores only the final answer; a process reward scores each intermediate step. Lightman et al. (2023) collected human step-level labels on mathematical solutions and found a process reward model (PRM) more effective than an outcome reward model (ORM) at selecting correct solutions among many samples. Process supervision gives denser credit assignment and penalizes lucky answers reached by wrong reasoning. It is expensive: human step labels are costly, and automatic step labels are estimated by Monte Carlo, completing each prefix many times and scoring it by the fraction of completions that reach the right answer (Wang et al., 2024), which costs many rollouts per step. Learned PRMs can also be exploited. Outcome verifiers are sometimes stronger precisely because they are simpler: a final-answer check cannot be gamed by writing steps that look correct to a learned grader. Large-scale reasoning RL has mostly relied on outcome rewards.

### Selection at inference: best-of-$`n`$, self-consistency, and search

Given a model that sometimes solves a problem, sampling $n$ solutions and selecting one improves accuracy. **Best-of-$`n`$** with a verifier or reward model picks the highest-scoring sample; with a perfect verifier, accuracy becomes pass@$`n`$ (Chapter 11), the probability that at least one of $n$ samples is correct. **Self-consistency** (majority voting; Wang et al., 2023) samples several reasoning chains and returns the most common final answer, with no verifier. It works because errors tend to scatter across different wrong answers while correct reasoning converges on the same answer; it fails when the model is systematically wrong or when answers are not easily compared. **Search** uses a PRM or value estimate to guide step-by-step expansion (beam search over steps, MCTS), spending compute where it is most useful.

### Rejection sampling and expert iteration

Sample $k$ solutions per training problem, keep those that pass the verifier, and fine-tune on them; repeat. This is rejection-sampling fine-tuning, or expert iteration (STaR; Zelikman et al., 2022): each round is policy improvement, with search (sampling plus filtering) as the improvement operator and SFT as the distillation step, resembling policy iteration. It needs a bootstrapping threshold: problems the model never solves provide no data, so the model must already solve some fraction; cold-start data (a small set of high-quality demonstrations of the desired reasoning format) or curricula from easy to hard problems get it started. The useful training regime is problems the model solves sometimes, neither always nor never. Self-training on its own outputs can collapse diversity, so mixing in fresh data and keeping several distinct solutions per problem helps. Policy-as-amortized-search has a ceiling: distillation can at best reproduce what search found.

### GRPO

Group relative policy optimization (Shao et al., 2024) is PPO without a learned critic. For each prompt $x$, sample a group of $G$ responses $y_1,\ldots,y_G$ from the current policy, score them with rewards $R_1,\ldots,R_G$, and give every token of response $i$ the same advantage, the reward standardized within the group:

```math
\hat A_i=\frac{R_i-\mathrm{mean}(R_{1:G})}{\mathrm{std}(R_{1:G})+\epsilon}.
```

Then maximize a PPO-style clipped objective with these advantages, usually with a KL penalty to a reference model added directly to the loss (with the $k_3$ estimator) rather than folded into the reward:

```math
\mathcal{J}(\theta)=\mathbb{E}\Big[\frac1G\sum_i\frac{1}{|y_i|}\sum_t\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1\pm\epsilon)\hat A_i\big)-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\text{ref}})\Big],\qquad\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,< t})}{\pi_{\text{old}}(y_{i,t}\mid x,y_{i,< t})}.
```

**Why the group baseline works.** The mean reward of other samples for the same prompt is a Monte Carlo estimate of $V(x)$, the expected reward of the policy on that prompt. Subtracting it is the baseline of the policy-gradient theorem (Chapter 29): it removes prompt difficulty, which otherwise dominates reward variance (easy prompts give high rewards to every response). Same-prompt grouping is essential, since baselines from other prompts would not remove this. For iid groups of the same fixed size, including a response's own reward in the mean preserves the expected unnormalized gradient direction but changes its scale: the leave-one-out baseline $\frac{1}{G-1}\sum_{j\neq i}R_j$ (RLOO; Ahmadian et al., 2024), which is independent of sample $i$ and therefore exactly unbiased, gives advantages equal to $\frac{G}{G-1}$ times the mean-subtracted ones, so the two differ only by a constant scale. Bias enters through the division by the group standard deviation, which depends on every sample. GRPO avoids a learned critic, not value information: it obtains the baseline by Monte Carlo instead, at the cost of $G$ samples per prompt, which play the role of a critic's estimate with variance shrinking as $1/G$.

**Binary rewards.** Suppose a group has $G$ samples and $k$ of them are correct. Write $\hat p=k/G$ for the observed success fraction. Using divisor $G$, the group variance is $\hat p(1-\hat p)$ because $R^2=R$ for a binary reward $R$. For a mixed group, divide the centered reward by the group’s standard deviation. Ignoring the small stabilizing epsilon gives $\sqrt{(1-\hat p)/\hat p}$ for a correct response and $-\sqrt{\hat p/(1-\hat p)}$ for an incorrect one. If all rewards match, the centered rewards and the reward-driven advantages are zero. Any explicit KL or entropy term can still have a gradient.

For the probability of getting a mixed group before sampling, use $p$ for the policy’s success probability on this prompt. If the $G$ samples are independent, the chance of all correct is $p^G$ and of all wrong is $(1-p)^G$. The remaining probability is $1-p^G-(1-p)^G$. For $p=0.2$ and $G=4$, this is $0.5888$. In a realized group with one success, $\hat p=1/4$ and the successful response’s standardized advantage is $\sqrt{3}$.

**Standard-deviation normalization** equalizes the scale of advantages across prompts, but it upweights prompts with low reward variance, those that are almost always or almost never solved, relative to their information content, and it amplifies noise when variance is tiny. Dr. GRPO (Liu et al., 2025) drops the standard-deviation division and the per-response length normalization, arguing both introduce biases; inclusive group-mean subtraction alone scales the expected unnormalized score gradient by $(G-1)/G$ for iid groups of fixed size $G>1$; a leave-one-out mean, or an explicit $G/(G-1)$ correction, preserves its expectation.

**Length normalization.** Dividing each response's token losses by its own length (sequence averaging) gives every response equal total weight, so tokens of long responses get less gradient each; for incorrect answers, this penalizes long wrong responses less per token, a pressure toward longer wrong answers. Averaging over all tokens in the batch (token averaging) weights long responses more. Each choice introduces a bias; the important point is to choose deliberately and monitor response length.

**Every token shares the trajectory advantage.** GRPO assigns the same advantage to all tokens of a response, with no per-token credit assignment; with many samples, tokens that consistently appear in correct responses are reinforced on average. Process rewards can supply token- or step-level advantages, normalized per step rather than summed over arbitrary numbers of tokens, so that long chains are not automatically favoured.

**GRPO does not make RL cheap.** Removing the critic saves memory and a forward-backward pass, but generation of $G$ long responses per prompt dominates cost; memory still scales with the number of generated continuations and their KV caches.

### What reasoning RL learns

**Length emergence.** DeepSeek-R1-Zero (DeepSeek-AI, 2025), trained with outcome-reward RL from a base model, spontaneously produced longer chains of thought with self-verification and backtracking as training progressed. Longer reasoning can help because a 10,000-token trajectory performs far more serial computation than a short answer: each generated token is another forward pass through the network conditioned on everything before it. But length can also become a reward hack (longer outputs explore more candidate answers or simply cost more), so the conditional value of length should be measured: accuracy as a function of length for fixed problems, not only average length.

**RL as distribution sharpening.** Much of the gain from RL on verifiable rewards can be explained as sharpening: shifting probability toward solutions the base model could already produce with lower probability, raising pass@1 toward the base model's pass@$`k`$. Some studies find that at large $k$, base models' pass@$`k`$ matches or exceeds RL-trained models', suggesting limited expansion of capability; others report new behaviours emerging with long training. Pure RL can discover behaviours absent from demonstrations, as R1-Zero did with self-reflection, but whether RL extends the support of solvable problems, rather than reweighting it, is an open empirical question.

**Distillation versus direct RL for small models.** Fine-tuning a small model on reasoning traces of a large RL-trained model often outperforms running RL on the small model directly, because the small model cannot discover the strategies itself within a reasonable budget; teacher reasoning quality matters.

**Pitfalls.** Data leakage is especially dangerous under RL: if test problems or their answers are in the training set, RL will find and exploit them. Rewards based only on final answers can encourage shortcuts (guessing answer formats, exploiting answer extraction). Catastrophic forgetting of non-reasoning skills requires mixing other data or rewards. Tool use during reasoning (code execution, search) improves credit assignment through precise feedback, but tool calls change the environment state, making replay and parallel rollouts harder.

### Test-time compute

Accuracy can be improved by spending more compute at inference: longer reasoning, more samples with voting or verification, or search. Snell et al. (2024) found that adaptive allocation, spending more on harder problems and less on easy ones, can substitute for large increases in model size on some tasks. Training-time and test-time compute are partially substitutable; the best split depends on how often the model will be used. Adaptive budgets use the model's confidence (agreement among samples, verifier scores) to stop early. Evaluations must report the sampling budget: comparing a model with 64 samples and majority voting against one with a single greedy sample is not a fair comparison.

## Evaluating post-training

### Quality versus divergence

Plot evaluation metrics against the KL divergence from the reference model during training, or against best-of-$`n`$'s $n$: true quality rises then falls once the policy overoptimizes the proxy reward (Chapter 35). The proxy reward is not an evaluation. Independent evaluation sources, such as a different reward model, human raters, verifiable benchmarks, and LLM judges validated against humans, must be used to choose checkpoints, and training should stop when independent evaluation peaks.

### Human and model judges

Human pairwise evaluation compares two systems' responses to the same prompts; aggregate win rates need confidence intervals by bootstrapping over prompts (Chapter 4), and ties must be handled consistently. LLM-as-judge evaluation (MT-Bench, AlpacaEval, Arena-Hard) scales cheaply but has known biases: position bias (test by swapping order and checking consistency), length bias (judges prefer longer answers; length-controlled win rates regress out length), self-preference (a judge favours outputs of its own model family), and susceptibility to confident or well-formatted wrong answers. Reference-answer leakage, providing the judge with an answer that the evaluated model may have seen, distorts results. Judge ensembles and periodic human validation reduce these risks. Crowdsourced arenas aggregate many users' pairwise preferences into Bradley-Terry ratings; they reflect user preferences, including style preferences, rather than correctness.

### Regression suites and trade-offs

Every post-training change should run a fixed regression suite covering capabilities (knowledge, math, code, multilingual, long context, tool use), safety (harmful request refusal, jailbreak robustness), over-refusal (benign prompts resembling harmful ones), instruction following and format compliance, and calibration (whether stated confidence matches accuracy, and whether the model abstains when it should). Helpfulness and harmlessness trade off; report the Pareto frontier rather than one number. Reward hacking should be searched for actively: inspect samples with the highest rewards, compare reward gains with independent metrics, and probe known exploits (length, flattery, formatting, hedging). Counterfactual evaluation, changing one attribute of a prompt (the user's stated opinion, the answer's position) and checking that behaviour changes appropriately, tests sycophancy and robustness. Private and rotating evaluation sets limit contamination and overfitting to public benchmarks.

**Symptom patterns.** Reward improving with stable KL while a benchmark regresses suggests the reward misses something the benchmark measures, or forgetting. A benchmark improving while response length doubles suggests the benchmark or its judge rewards length. Look at samples before trusting either.

### The data flywheel

Evaluation drives data generation: failures found in evaluation become targeted training data. Static preference datasets become stale as the policy changes, because they stop covering the policy's own outputs; policy-generated preference data, labelled by humans or judges, keeps them relevant. Active learning selects prompts where models disagree or reward models are uncertain. For reasoning, frontier sampling selects problems solved sometimes. Everything should be versioned, models, data, prompts, reward models, judges, evaluation sets, because post-training results are only interpretable with their full provenance.

## Post-training as a distributed system

A post-training cluster runs several workloads with different profiles. SFT and DPO are ordinary training (compute-bound, data-parallel with sharding). RL alternates generation, which is inference (memory-bandwidth-bound, best served by an inference engine with continuous batching and paged KV caches, Chapter 44), with scoring (reward models, reference models, verifiers) and training (compute-bound).

**Rollout volume.** A GRPO step with 512 prompts, groups of 16, and 8,000-token responses generates about 65 million tokens. Generation of long responses is the bottleneck; length variance causes stragglers, since a group or batch waits for its longest response. Dynamic batching, overlapping generation with training, and capping length help.

**Disaggregated RL.** Separate pools of GPUs run generation (rollout workers) and training (learners), with weights synchronized from learner to rollout workers after each update (or every few updates). Synchronous designs wait for all rollouts before updating; asynchronous designs let rollouts proceed with slightly stale weights (policy lag), corrected by importance ratios or tolerated within PPO's clip. Groups must be generated by one policy version for GRPO's baseline to be valid. Reference and reward scoring can share the rollout pool. Code verifiers run in sandboxes with their own throughput limits; caching rewards for duplicate trajectories saves compute. Raw reward components should be stored, not only their weighted sum, so reward definitions can be changed and analysed later.

**Choosing a method.** Start with SFT on high-quality data. Use DPO or its variants for preference alignment when good pairs exist and on-policy sampling is too expensive. Use GRPO-style RL with verifiable rewards for reasoning domains with reliable checkers and problems at the model's frontier. Use PPO with a critic when rewards are dense or per-step, or when on-policy optimization against a learned reward is needed and the infrastructure exists; GRPO is unattractive when rewards are expensive to compute per sample or when responses are so long that groups are prohibitive. The deepest recurring principle is that every post-training method optimizes a proxy: demonstrations, preferences, a reward model, or a verifier. Success depends on keeping the proxy close to the true objective where the policy actually operates, and on independent evaluation that detects when it is not.

## From a population objective to a finite training surrogate

### Complete the variational argument behind DPO

At one prompt, let the reference distribution be $q(y)$ and maximize $`J(p)=\mathbb{E}_p[r(y)]-\beta\mathrm{KL}(p\Vert q)`$ with $\beta>0$. Assume the normalizer $Z=\sum_yq(y)e^{r(y)/\beta}$ is finite and restrict attention to reference-supported outputs. Define $p^\ast(y)=q(y)e^{r(y)/\beta}/Z$. Substituting into the KL gives

```math
\begin{aligned}
\beta\mathrm{KL}(p\Vert p^\ast)
&=\beta\mathrm{KL}(p\Vert q)-\mathbb{E}_p[r]+\beta\log Z,\\
J(p)&=\beta\log Z-\beta\mathrm{KL}(p\Vert p^\ast).
\end{aligned}
```

The optimum is therefore $p^\ast$. Rearranging yields $r(y)=\beta\log(p^\ast(y)/q(y))+\beta\log Z$. The prompt-dependent normalizer cancels between a preferred and rejected response, producing the DPO logistic margin. This derivation relates a population preference model to a KL-regularized optimum; it does not prove that minimizing a separable finite pair dataset constrains every output's KL. Reference support matters: an output assigned exactly zero probability by $q$ cannot receive positive mass at finite forward KL.

Finite deterministic pairs can keep improving their empirical logistic likelihood as margins grow. Contradictory comparisons, distribution shift, limited model capacity, and annotation noise further separate the fitted objective from the ideal population argument. Treat the reference as part of the derivation and monitor actual generation quality, rather than inferring a hard divergence bound from the presence of $\beta$ in a loss expression.

### A sequence preference is a direction in parameter space

For margin $\Delta=\beta[(\log p_w-\log q_w)-(\log p_l-\log q_l)]$, the gradient is $-\beta\sigma(-\Delta)(g_w-g_l)$, where $g_w=\nabla\log p_w$ and $g_l=\nabla\log p_l$. Along a small gradient-descent step, the preferred log-probability changes to first order by a quantity proportional to

```math
g_w^\top(g_w-g_l)=\Vert g_w\Vert ^2-g_w^\top g_l.
```

This can be negative when the gradients are strongly aligned and the rejected gradient has a larger projection on $g_w$. The margin can improve while the preferred likelihood falls. The two log-probabilities are not independent trainable coordinates. Shared tokens, normalization, and shared network parameters couple them. This is the precise limitation of the shorthand that DPO "raises chosen probability and lowers rejected probability". A chosen-response likelihood term can counteract some undesired movement, but its weight changes the optimization problem.

### Group means create a finite-sample policy-gradient effect

Let $G$ independent responses to one prompt have rewards $R_i$ and scores $g_i=\nabla\log\pi(Y_i\mid x)$. Use $\bar R=G^{-1}\sum_jR_j$ as a baseline and ignore standard-deviation normalization for the moment. Since the baseline includes each response's own reward,

```math
\mathbb{E}[g_i(R_i-\bar R)]
=\left(1-\frac1G\right)\mathbb{E}[g_iR_i].
```

The other rewards are independent of $g_i$, whose mean is zero. A leave-one-out baseline $\bar R_{-i}$ removes the self-dependence and preserves the unscaled score expectation. A constant factor shared by every prompt can be absorbed into an update scale, but changing group size across prompts changes their relative weighting unless corrected. Dividing by a random within-group standard deviation introduces additional reward-dependent weighting and cannot generally be justified as a constant learning-rate change.

With two unequal binary rewards and population-standard-deviation normalization, the standardized advantages are exactly $+1$ and $-1$. When all responses have the same reward, centered advantages vanish; epsilon handling does not create a correctness signal. A prompt that the policy never solves and one it always solves can both contribute zero verifier-based within-group gradient. Track success frequency, group reward variance, the fraction of nonzero groups, and diversity rather than only average reward. Correlated samples reduce the effective information further; the independent-response derivation must be adjusted if responses share stochastic search state or other coupling.

### Pass-at-k is a sampling-protocol quantity

With independent identically distributed samples and per-sample success probability $p$, pass-at-k is $1-(1-p)^k$. Given $n$ exchangeable sampled outputs containing $c$ successes, $1-\binom{n-c}{k}/\binom nk$ is the unbiased estimator of the success probability for a size-k subset under that sampling experiment. It does not justify treating beam-search candidates, correlated revisions, or adaptive verifier-guided samples as independent draws with one common $p$. Report the decoding method, temperature, compute per sample, and verifier definition. Increasing the sample budget can improve pass-at-k without improving the policy's single-attempt reliability; conversely, concentrating mass on a narrow set of solutions can improve pass-at-1 while reducing diversity under other budgets.

### Laboratory: variational optimum and group-baseline factor

```python
def preference_depth_checks():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    q = np.array([0.2, 0.5, 0.3])
    reward = np.array([1., -1., 2.])
    beta = 0.7
    logz = logsumexp(np.log(q)+reward/beta)
    optimum = np.exp(np.log(q)+reward/beta-logz)
    p = np.array([0.4, 0.3, 0.3])
    objective = p @ reward-beta*(p @ np.log(p/q))
    decomposed = beta*logz-beta*(p @ np.log(p/optimum))
    assert np.isclose(objective, decomposed)
    probability, group = 0.3, 3
    centered_gradient = 0.0
    loo_gradient = 0.0
    for ys in itertools.product((0, 1), repeat=group):
        ys = np.array(ys)
        mass = np.prod(np.where(ys == 1, probability, 1-probability))
        score = ys-probability  # Bernoulli score in the logit parameter.
        centered_gradient += mass*np.mean(score*(ys-ys.mean()))
        loo = (ys.sum()-ys)/(group-1)
        loo_gradient += mass*np.mean(score*(ys-loo))
    true_gradient = probability*(1-probability)
    assert np.isclose(centered_gradient, (1-1/group)*true_gradient)
    assert np.isclose(loo_gradient, true_gradient)
    assert np.allclose((np.array([0., 1.])-0.5)/0.5, [-1, 1])
    print("preference depth: KL optimum, group self-baseline bias, leave-one-out passed")
preference_depth_checks()
```

## Mechanisms in depth: optima, selection, process rewards, and evaluation statistics

This section derives the quantitative behaviour behind the methods above: where DPO and IPO put their population optimum, what the reference-free and unpaired objectives optimize, when majority voting converges to the wrong answer, how an imperfect verifier caps best-of-$`n`$, why process rewards should be potential differences, how group size trades informative prompts against informative samples, how many prompts a win-rate comparison needs, and how much KV-cache memory a rollout group occupies. The code at the end of the section reproduces every number.

### Where DPO and IPO put their optimum

Fix one prompt and two responses, and let $h=\log\frac{\pi_\theta(y_1)}{\pi_{\text{ref}}(y_1)}-\log\frac{\pi_\theta(y_2)}{\pi_{\text{ref}}(y_2)}$ be the policy's log-ratio margin. If annotators prefer $y_1$ with probability $p$, the expected DPO loss is $-p\log\sigma(\beta h)-(1-p)\log\sigma(-\beta h)$, a logistic loss in $\beta h$ whose derivative vanishes at

```math
\beta h^\star=\log\frac{p}{1-p}.
```

The optimum margin is the logit of the preference probability divided by $\beta$, so DPO learns calibrated preference strength through $h$, and for $p\to1$ the optimum moves to infinity. With $\beta=0.1$, the laboratory finds optimal margins of 4.05, 21.97, and 45.95 for $p=0.6$, $0.9$, and $0.99$; for $p=1$ there is no finite analytic optimum, and a numerical optimizer can stop only because its search is bounded or its floating-point logistic loss has saturated. Deterministic preferences in a finite dataset make every observed pair look like $p=1$, which is the overfitting problem of Azar et al. (2023): the implicit regularization by $\beta$ disappears exactly where the data are cleanest.

IPO replaces the logistic loss with a squared loss toward a fixed target. With pairs presented in both orders, its expected loss is $p\big(h-\frac{1}{2\tau}\big)^2+(1-p)\big(-h-\frac{1}{2\tau}\big)^2$, minimized at

```math
h^\star=\frac{2p-1}{2\tau},
```

which is bounded by $1/(2\tau)$ even for $p=1$ (the laboratory gives 1.0, 4.0, 4.9, and 5.0 for $\tau=0.1$ and $p=0.6$, $0.9$, $0.99$, and $1$). IPO's margin is linear in $p$ rather than logistic, so it does not represent preference strength as a probability; it trades logistic preference calibration for a finite optimum of this observed pair's margin. A bound on finitely many margins is not a bound on the full policy KL: probability can still move to responses absent from the comparison data.

The implicit reward $\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ inherits the identifiability of Bradley–Terry rewards (Chapter 35): two reward functions that differ by a function of the prompt alone induce the same optimal policy and the same preference probabilities, so DPO's reward is determined only up to a prompt-dependent shift. Rafailov et al. (2023) show that every equivalence class of rewards under such shifts is represented by the reparameterization, which is the sense in which DPO loses no generality relative to RLHF with a Bradley–Terry reward model.

### The reference-free and unpaired objectives in formulas

SimPO (Meng et al., 2024) uses the length-normalized log-likelihood as the reward and requires a margin $\gamma$:

```math
\mathcal{L}_{\text{SimPO}}=-\log\sigma\Big(\frac{\beta}{\vert y_w\vert}\log\pi_\theta(y_w\mid x)-\frac{\beta}{\vert y_l\vert}\log\pi_\theta(y_l\mid x)-\gamma\Big).
```

Dividing by length removes the direct sum-over-tokens factor, but does not eliminate length preferences or make the score the sequence sampling probability. Ordinary autoregressive generation uses a product of conditional token probabilities; its length-normalized geometric mean is a different ranking criterion. Without a reference, nothing ties the absolute likelihood of the chosen response to its starting value.

ORPO (Hong et al., 2024) adds an odds-ratio term to the SFT loss. With the length-normalized likelihood $P_\theta(y\mid x)=\exp\big(\frac{1}{\vert y\vert}\sum_t\log\pi_\theta(y_t\mid x,y_{< t})\big)$ and odds $P/(1-P)$,

```math
\mathcal{L}_{\text{ORPO}}=\mathcal{L}_{\text{SFT}}(y_w)-\lambda\log\sigma\Big(\log\frac{\mathrm{odds}_\theta(y_w\mid x)}{\mathrm{odds}_\theta(y_l\mid x)}\Big).
```

The SFT term is the anchor that the reference provides in DPO; ORPO is therefore not "DPO without a reference" but a single-stage replacement for SFT followed by preference optimization.

KTO (Ethayarajh et al., 2024) needs only a label saying whether a single response is desirable. With $r_\theta=\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ and a reference point $z_0$, a detached reference statistic computed from mismatched prompt-response pairs in the batch and clamped to be nonnegative. This is a practical surrogate for a policy KL reference point, not an unbiased on-policy KL estimate, the value of a response is $\lambda_D\sigma\big(\beta(r_\theta-z_0)\big)$ if it is desirable and $\lambda_U\sigma\big(\beta(z_0-r_\theta)\big)$ if it is undesirable, and the loss is $\lambda_y$ minus the value. The sigmoid saturates on both sides, which, like IPO's target, limits how far a single example can push the policy, and the weights $\lambda_D,\lambda_U$ correct for imbalance between desirable and undesirable examples.

### Self-consistency converges to the plurality answer

Majority voting over $k$ samples returns the most frequent final answer. By the law of large numbers, the answer frequencies converge to their probabilities, so as $k\to\infty$ majority voting returns the answer with the highest probability under the model, the mode of the answer distribution, which is the correct answer only if the correct answer is more likely than every individual wrong answer. The condition is a plurality condition, weaker than $p>1/2$ but not implied by a high single-sample accuracy. In the laboratory, with correct-answer probability 0.4 and the remaining mass spread over six wrong answers of 0.1 each, accuracy rises from 0.40 with one sample to 0.60 with 5, 0.95 with 25, and 1.00 with 101. With the same 0.4 but a single wrong answer of probability 0.5, accuracy falls with more samples: 0.40, 0.39, 0.30, and 0.14. Majority voting amplifies whatever the model's most likely answer is, which is why it helps on problems where errors scatter (arithmetic slips) and hurts on problems with a common misconception.

### Best-of-$`n`$ with an imperfect verifier

Let a sample be correct with probability $p$, and let the verifier accept correct samples with probability $a$ and wrong ones with probability $b$. Returning a uniformly random accepted sample, or a random sample when none is accepted, gives, with $q=pa+(1-p)b$ the acceptance probability of one sample,

```math
\mathrm{acc}(n)=\big(1-(1-q)^n\big)\frac{pa}{q}+(1-q)^n\frac{p(1-a)}{1-q},
```

because an accepted sample is correct with probability $pa/q$ and a rejected one with probability $p(1-a)/(1-q)$. As $n$ grows, accuracy approaches the precision of the verifier, $pa/(pa+(1-p)b)$, not 1. With $p=0.3$, $a=0.9$, and $b=0.2$, accuracy is 0.30 at $n=1$, 0.585 at $n=4$, and 0.659 at $n=16$ and beyond, matching simulation to within 0.005. Two practical conclusions follow. Increasing $n$ beyond the point where some sample is almost always accepted buys nothing; only a better verifier does. And reporting pass@$`n`$, which assumes a perfect verifier, overstates what a system with a learned reward model or LLM judge will achieve with the same samples.

### Process rewards: Monte Carlo labels and potential-based shaping

Monte Carlo step labels estimate the probability $q$ that a reasoning prefix leads to a correct answer by completing it $m$ times. The estimate is binomial, with standard error $\sqrt{q(1-q)/m}$: for $q=0.3$, 0.162 with $m=8$ and 0.057 with $m=64$ (simulation agrees). With $m=8$, a prefix that succeeds 30% of the time is labelled as a certain failure 5.8% of the time, so hard but correct steps are systematically mislabelled at small budgets; the labelling cost is $m$ completions per step per solution.

How the step scores enter the reward also matters. If a PRM gives every correct-looking step a positive reward and these are summed, the return grows with the number of steps, and the policy learns to write more steps: a chain of 20 steps at 0.1 per step collects 2.0, a chain of 5 collects 0.5, for the same final answer. Potential-based shaping (Ng, Harada, and Russell, 1999) avoids this. With a potential $\Phi$ over states, here the PRM's estimated probability of success after each prefix, the shaping reward $F(s,s')=\gamma\Phi(s')-\Phi(s)$ telescopes along any trajectory: for $\gamma=1$, $\sum_tF(s_t,s_{t+1})=\Phi(s_T)-\Phi(s_0)$, which depends only on the endpoints. Both chains then receive $0.8$ in the laboratory because they have the same endpoints. Policy invariance requires an additional boundary condition: in an episodic task set the terminal potential to zero (or a common constant for a fixed undiscounted horizon), or retain the continuing-task limit with bounded potential and discount below one. A response-dependent terminal potential changes the terminal objective. In general the discounted shaping return is $-\Phi(s_0)+\gamma^T\Phi(s_T)$, so prefix-value differences alone do not guarantee invariance. The check below includes a terminal-potential counterexample and its zero-terminal repair. [Ng, Harada, and Russell (1999)](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) give the policy-invariance theorem; a PRM can also deliberately define a new objective instead of serving as invariant shaping.

### Choosing the group size

With binary rewards and success probability $p$ on a prompt, a group of $G$ samples carries gradient only if it is mixed, which happens with probability $1-p^G-(1-p)^G$. For a fixed budget of samples, group size trades two quantities. The fraction of samples in informative groups rises with $G$: for a hard prompt with $p=0.05$ it is 0.19 at $G=4$, 0.56 at $G=16$, and 0.96 at $G=64$. The number of distinct informative prompts per 1,024 samples falls: 47.5 at $G=4$, 35.8 at $G=16$, and 15.4 at $G=64$ (the same values hold for $p=0.95$ by symmetry, and at $p=0.5$ the counts are 224, 64, and 16). Large groups are needed to obtain any signal from prompts near the edges of the model's ability and give a lower-variance baseline; small groups spread the budget over more prompts, which reduces the variance contributed by prompt sampling. Filtering prompts toward intermediate success rates relaxes the trade-off, which is the motivation for dynamic sampling.

### Win rates: sample size and length control

A pairwise win rate near 50% estimated from $n$ independent prompts has standard error about $0.5/\sqrt n$, so a 95% interval of half-width 0.02 needs $n=(1.96\times0.5/0.02)^2\approx2{,}401$ prompts. Comparisons on a few hundred prompts can therefore resolve differences of about 5 to 7 points, not 1 or 2. Ties, multiple samples per prompt, and multiple judges per response make the observations dependent, and the interval should be computed by bootstrapping over prompts (Chapter 4).

A judge that prefers longer answers inflates the win rate of a verbose system. Length-controlled AlpacaEval (Dubois et al., 2024) fits a logistic regression of the judge's preference on a quality term and the length difference, then reports the predicted win rate with the length difference set to zero. In the laboratory, two systems have equal quality on average but one writes longer answers, and the simulated judge's logit includes $0.8$ times the standardized length difference: the raw win rate is 0.579, the fitted length coefficient 0.785, and the length-controlled win rate 0.506. The correction assumes that length affects the judgment through the modelled term only; if longer answers are genuinely better on some prompts, part of a real improvement is removed with the bias.

### KV-cache memory of a rollout group

For a model with 80 layers, 8 key-value heads of dimension 128, and bf16 storage, the cache holds $2\times80\times8\times128\times2=327{,}680$ bytes, 0.3125 MiB, per token (Chapter 44). A GRPO group of 16 samples with a 1,024-token prompt and 8,192-token responses needs 45.0 GiB of cache without prefix sharing and 40.3 GiB with the prompt stored once: prefix sharing saves only the prompt's share, which is small when responses are long. Generation memory therefore scales with $G$ times the response length, which limits how many groups a rollout worker can decode at once and is why long-response reasoning RL needs large inference pools even when the trained model is of moderate size.

```python
# Checks for the derivations of this section.
import numpy as np, torch
from math import comb
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Population optimum of the log-ratio margin h for preference probability p: DPO gives beta h = logit(p), IPO gives h = (2p - 1)/(2 tau).
beta, tau = 0.1, 0.1
for p in (0.6, 0.9, 0.99, 1.0):
    dpo = minimize_scalar(lambda h: -(p * np.log(1 / (1 + np.exp(-beta * h))) + (1 - p) * np.log(1 / (1 + np.exp(beta * h)))), bounds=(-500, 500), method='bounded').x
    ipo = minimize_scalar(lambda h: p * (h - 1 / (2 * tau)) ** 2 + (1 - p) * (-h - 1 / (2 * tau)) ** 2, bounds=(-500, 500), method='bounded').x
    print(f"1. p={p}: DPO optimum h {dpo:8.2f} (logit(p)/beta = {np.log(p / (1 - p)) / beta if p < 1 else float('inf'):.2f}), IPO optimum h {ipo:.3f} (formula {(2 * p - 1) / (2 * tau):.3f})")

# 2. Self-consistency: majority vote over k samples, correct with prob p, wrong answers spread over m alternatives.
def majority_acc(p, wrong, k, trials=40000):
    probs = np.r_[p, wrong]; draws = rng.multinomial(k, probs, size=trials)
    top = draws.max(1, keepdims=True); winners = (draws == top)
    return (winners[:, 0] / winners.sum(1)).mean()          # ties broken uniformly
for name, wrong in (("spread", [0.1] * 6), ("concentrated", [0.5, 0.1])):
    print(f"2. p=0.4, {name} errors {wrong}:", {k: round(majority_acc(0.4, wrong, k), 3) for k in (1, 5, 25, 101)})

# 3. Best-of-n with an imperfect verifier (accepts correct w.p. a, wrong w.p. b); return a random accepted sample, else a random sample.
def bon_verifier(p, a, b, n):
    q = p * a + (1 - p) * b                       # probability one sample is accepted
    p_none = (1 - q) ** n
    return (1 - p_none) * p * a / q + p_none * p * (1 - a) / (1 - q)
for n in (1, 4, 16, 256):
    sim = []
    for _ in range(20000):
        c = rng.random(n) < 0.3; acc = np.where(c, rng.random(n) < 0.9, rng.random(n) < 0.2)
        pool = np.flatnonzero(acc) if acc.any() else np.arange(n); sim.append(c[rng.choice(pool)])
    print(f"3. n={n:3d}: accuracy {np.mean(sim):.3f} (formula {bon_verifier(0.3, 0.9, 0.2, n):.3f}); limit p a / (p a + (1 - p) b) = {0.27 / (0.27 + 0.14):.3f}")

# 4. Process rewards: summing a positive per-step reward favours long chains; potential differences telescope to Phi(end) - Phi(start).
step_reward = 0.1
for steps in (5, 20):
    phi = np.linspace(0.2, 1.0, steps + 1)          # value estimate after each step of a correct chain
    print(f"4. chain of {steps:2d} steps: sum of per-step rewards {steps * step_reward:.1f}, sum of potential differences {np.sum(np.diff(phi)):.2f}")

# Same endpoints suffice for the example, but not for a policy-invariance theorem.
true_return = np.array([1., 0.]); initial_phi = 0.2
terminal_phi = np.array([0., 2.])
assert (true_return + terminal_phi - initial_phi).argmax() != true_return.argmax()
assert (true_return - initial_phi).argmax() == true_return.argmax()
print("4b. varying terminal potentials can reverse the optimal action; zero terminal potentials preserve it")

# A fixed observed-pair margin does not bound full-policy KL.
ref_pair = np.array([.49, .51-1e-12, 1e-12])
margin_target = 2.
ratio_pair = np.exp(margin_target) * ref_pair[0] / ref_pair[1]
margin_checks, kl_checks = [], []
for pair_mass in (.999, .001):
    candidate = np.array([pair_mass*ratio_pair/(1+ratio_pair), pair_mass/(1+ratio_pair), 1-pair_mass])
    margin_checks.append(np.log(candidate[0]/ref_pair[0])-np.log(candidate[1]/ref_pair[1]))
    kl_checks.append(np.sum(candidate*np.log(candidate/ref_pair)))
assert np.allclose(margin_checks, margin_target) and kl_checks[1] > 20
print("4c. same pair margins:", margin_checks, "different full-policy KL:", kl_checks)

# 5. Monte Carlo step labels: m completions estimate the prefix success probability with standard error sqrt(q(1-q)/m).
q = 0.3
for m in (8, 64):
    est = rng.binomial(m, q, 100000) / m; print(f"5. m={m}: std of the estimate {est.std():.4f} (formula {np.sqrt(q * (1 - q) / m):.4f}), P(estimate = 0) {np.mean(est == 0):.4f}")

# 6. GRPO: fraction of informative (mixed) groups and expected number of informative prompts for a fixed sample budget.
budget = 1024
for p in (0.05, 0.5, 0.95):
    mixed = {G: 1 - p ** G - (1 - p) ** G for G in (4, 8, 16, 64)}
    print(f"6. success rate {p}: P(mixed group)", {G: round(v, 3) for G, v in mixed.items()},
          f" informative prompts per {budget} samples", {G: round(budget / G * v, 1) for G, v in mixed.items()})

# 7. Win-rate evaluation: prompts needed for a 95% interval of half-width 0.02 near 50%; a length-biased judge and a length-controlled fit.
print("7. prompts for half-width 0.02:", int(np.ceil((1.96 * 0.5 / 0.02) ** 2)))
n = 20000; quality = rng.normal(0, 1, n); dlen = rng.normal(0.5, 1, n)    # system A is better by 0 on average but writes longer answers
logit = 0.0 + 1.0 * quality + 0.8 * dlen; win = rng.random(n) < 1 / (1 + np.exp(-logit))
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(C=1e6).fit(np.c_[quality, dlen], win)
lc = (1 / (1 + np.exp(-(lr.intercept_[0] + lr.coef_[0][0] * quality)))).mean()   # length difference set to zero
print(f"7b. fitted length coefficient {lr.coef_[0][1]:.3f} (true 0.8); raw win rate {win.mean():.3f}; length-controlled win rate {lc:.3f} (true quality advantage 0)")

# 8. KV cache for a GRPO group: 80 layers, 8 KV heads of dimension 128, bf16, 16 samples, 1k-token prompt + 8k-token responses.
per_tok = 2 * 80 * 8 * 128 * 2
full = per_tok * 16 * (1024 + 8192); shared = per_tok * (1024 + 16 * 8192)
print(f"8. KV bytes per token {per_tok} ({per_tok / 2**20:.4f} MiB); group without prefix sharing {full / 2**30:.1f} GiB, with {shared / 2**30:.1f} GiB")
```

## DPO learning dynamics: squeezing and likelihood displacement

The section "A sequence preference is a direction in parameter space" showed to first order that DPO can lower the preferred response's likelihood. Two mechanisms make that observation predictable, and both are now standard interview material.

**The squeezing effect of a negative gradient.** Consider one softmax output with logits $z$ and probabilities $p$, and a gradient step that lowers $\log p_l$ for a rejected token $l$: $\Delta z=-\eta\nabla_z\log p_l=-\eta(e_l-p)$. Every other logit rises by $\eta p_k$, so tokens that are already likely rise the most. The change in log-probability of a token $k\ne l$ is

```math
\Delta\log p_k=\Delta z_k-\sum_jp_j\Delta z_j=\eta\Big(p_k-\sum_jp_j^2+p_l\Big),
```

so a token gains probability only if $p_k>\sum_jp_j^2-p_l$, that is, only if it is more likely than the distribution's collision probability (minus the small $p_l$). The mass removed from $l$, and more, flows to the few most likely tokens; most other tokens *lose* mass. Ren and Sutherland (2024) call this the squeezing effect and show that it is strongest when the pushed-down token is already unlikely, which is the typical situation for an off-policy rejected response: the negative gradient sharpens the distribution toward its mode. In the laboratory, five gradient steps that push down a token of probability 0.0054 in a 20-token softmax raise the top token from 0.193 to 0.324, and 17 of the 19 other tokens lose probability (the first-order rule predicts 16 at the first step; the threshold rises as the top token grows).

**Likelihood displacement.** Razin et al. (2024) analyse the full DPO gradient in an unconstrained-features model, in which the hidden representations are treated as free parameters. For single-token responses with output embeddings $W_y$ and a trainable hidden vector $h$, the DPO margin depends on $h$ only through $(W_{y^+}-W_{y^-})^\top h$ (the log-partition function cancels), so every step moves $h$ along $W_{y^+}-W_{y^-}$, and

```math
\Delta\log\pi(y^+)\propto\big\langle W_{y^+}-\mathbb E_{\pi}[W_y],\ W_{y^+}-W_{y^-}\big\rangle.
```

The preferred response gains likelihood only if its embedding, centred by the model's mean embedding, has a positive projection on the difference between preferred and rejected embeddings. When the two embeddings are similar, the difference is small and dominated by directions that may favour other tokens, and the preferred likelihood falls while the margin still grows. For multi-token responses the authors define the **centred hidden embedding similarity** $`\mathrm{CHES}(y^+,y^-)=\langle\sum_kh^+_k,\sum_kh^-_k\rangle-\Vert\sum_kh^+_k\Vert^2`$, built from the hidden states that precede each token, and show that pairs with high CHES drive displacement. Filtering such pairs mitigated a striking failure in their experiments: training on refusal-versus-refusal pairs reduced Llama-3-8B-Instruct's refusal rate on harmful prompts from 74.4 to 33.4 percent, because mass displaced from the preferred refusal moved to harmful responses. The laboratory runs 30 DPO steps on 400 single-token pairs in this model: the single-token score $\langle W_{y^+}-\mathbb E W,\ W_{y^-}-W_{y^+}\rangle$ correlates at $-0.887$ with the change in the preferred log-probability, which fell in none of the lowest-quartile pairs and in all of the highest-quartile pairs. Remedies follow from the mechanism: curate pairs whose responses differ substantially, add a likelihood term on preferred responses (DPO-Positive, RPO), or sample pairs on-policy, where the rejected response is not already improbable.

## Online and offline preference optimisation: the coverage argument

DPO's derivation equates a population optimum with the RLHF optimum, but a finite offline dataset only constrains the policy where it has comparisons. With a policy class that generalises across responses (shared features), the fitted policy extrapolates into regions with no data, and whether that extrapolation is good depends on the inductive bias, not on preferences. On-policy methods sample comparisons where the current policy puts its mass, so each round corrects the region the policy actually occupies. The empirical picture is consistent with this but more nuanced: Tang et al. (2024) found a clear advantage of online over offline methods, yet in their ablations offline coverage and data quality alone did not explain it, and offline-trained policies were better pairwise classifiers but worse generators than online-trained ones; Tajwar et al. (2024) found that methods using on-policy sampling or a "negative gradient" on poor responses outperformed offline and maximum-likelihood objectives. Xu et al. (2024) reached the related conclusion that a carefully tuned PPO outperformed DPO across their benchmarks, attributing part of DPO's weakness to distribution shift between the policy and the preference data.

Theory makes the same point through **coverage**. Offline guarantees for KL-regularised preference optimisation require that the data cover the responses the optimal policy uses; when they do not, the learned implicit reward is unconstrained there. χPO (Huang et al., 2024) replaces the logarithmic link in DPO's implicit reward by one that adds a $\chi^2$-divergence penalty, which penalises leaving the data support more strongly than KL, and proves guarantees under single-policy coverage that DPO lacks. XPO (Xie et al., 2024) adds an exploration bonus to online DPO so that the sampling policy deliberately visits under-covered responses, with sample-efficiency guarantees.

The laboratory makes coverage concrete. Responses lie on a line $x\in[-3,3]$, the true reward rises to its maximum of 1 at $x=1$ and then falls, and the reference concentrates on $x<0$, with only 0.027 of its mass above zero. A policy that adds a quadratic function of $x$ to the reference logits is trained with DPO ($\beta=0.1$) on 400 pairs. Offline, with pairs from the reference, it reaches a true reward of $-0.109$ (mean position $-0.11$): the data say "larger $x$ is better" only where $x<0$, and the fitted curvature keeps the policy near the data. Online, with the same 400 pairs sampled in eight rounds from the current policy, it reaches $+0.519$ with mean position $+0.57$, close to the peak, because later rounds compare responses in the region the policy has moved to.

## Intransitive preferences and Nash learning

Bradley–Terry assumes a scalar utility, so its preferences are transitive. Aggregated human preferences need not be: if three annotator groups each rank three responses differently, the majority can prefer $a$ to $b$, $b$ to $c$ and $c$ to $a$. Fitting a scalar reward to cyclic preferences averages the cycle away, and the greedy policy picks one member of the cycle, which loses to another member most of the time.

Nash learning from human feedback (Munos et al., 2024) drops the scalar reward and works with the preference model $\mathcal P(y\succ y')$ directly. Define the preference of policy $\pi$ over $\pi'$ as $\mathcal P(\pi\succ\pi')=\mathbb E_{y\sim\pi,y'\sim\pi'}\mathcal P(y\succ y')$. The game is symmetric and constant-sum ($\mathcal P(\pi\succ\pi')+\mathcal P(\pi'\succ\pi)=1$), so it has a Nash equilibrium $\pi^\star$, and by the minimax theorem $\pi^\star$ is preferred to *every* policy with probability at least one half. When preferences are transitive and Bradley–Terry holds, the equilibrium concentrates on the highest-reward response, recovering RLHF's answer; when they are cyclic, it mixes over the cycle. Self-play algorithms (mirror descent on the game, and SPIN's related iterative scheme) approximate it, with KL regularisation toward a reference as in RLHF.

The laboratory has three responses in a 0.8-probability cycle and a fourth that loses to all of them with probability 0.9. The Bradley–Terry fit gives the cyclic three the same reward (0.549 each) and the fourth $-1.648$; the greedy policy picks one cyclic response, whose worst-case win rate against a best-responding opponent is 0.20. Hedge self-play converges to the uniform mixture over the cycle (0.333 each), whose worst-case win rate is 0.500.

## The 2025 revisions of GRPO

The GRPO objective written earlier in this chapter was revised several times in 2025. Chapter 152 derives the sequence-level ratio of GSPO, the rollout–training mismatch with its truncated importance-sampling correction, and the entropy dynamics of policy-gradient training, and reproduces the sharpening experiment; this section adds the revisions that concern the clipped objective itself.

**Clip-higher (DAPO).** For a positive-advantage sample, its own PPO objective becomes flat when its ratio exceeds $1+\epsilon$. That point corresponds to an absolute increase of $\epsilon p_{\mathrm{old}}$, smaller for rare tokens. Other samples can still push its probability higher. Suppose the old probability of action A was 0.1 and the new one is 0.13. Its positive term is flat with upper ratio 1.2. The other action has moved from 0.9 to 0.87, a ratio of about 0.967. With a negative advantage it still supplies a gradient that lowers its own probability and therefore raises A's. Clipping changes the incentive from each sample. It does not impose a probability limit on the updated policy. DAPO (Yu et al., 2025) decouples the bounds and raises the upper one ($\epsilon_{\mathrm{low}}=0.2$, $\epsilon_{\mathrm{high}}=0.28$ in the paper), which leaves the protection against collapsing probabilities unchanged and lets rare tokens grow faster. In the laboratory, one round of updates raises a rewarded token from 0.02 to 0.0243 with $\epsilon_{\mathrm{high}}=0.2$ and to 0.0258 with 0.28, against 0.9979 without clipping; a token starting at 0.5 reaches 0.6006 and 0.6419. DAPO's other changes are dynamic sampling (resample prompts whose groups are all correct or all wrong, which carry no gradient, as derived earlier), token-level averaging of the loss over all tokens in the batch (so long responses are not down-weighted per token), and a soft penalty for responses that approach the length limit.

**Dr. GRPO.** Liu et al. (2025) remove the per-response division by length and the division by the group standard deviation, whose biases this chapter derived (the length term favours long wrong answers; the standard deviation reweights prompts by their difficulty); they report similar accuracy with shorter incorrect responses.

**CISPO.** MiniMax-M1 (2025) observed that clipping removes the gradient of exactly the tokens whose probability changed most, which in long reasoning traces are often rare "fork" tokens (such as "wait" or "however") that start a reflection. CISPO clips the importance weight but keeps every token's gradient: the loss is $-\mathrm{sg}(\hat r_{i,t})\thinspace\hat A_i\log\pi_\theta(o_{i,t}\mid\cdot)$, with $\hat r$ the ratio clipped to a range and $\mathrm{sg}$ a stop-gradient, so the weight is bounded but no token is dropped. The paper reports a twofold speed-up over DAPO in a controlled comparison on Qwen2.5-32B. Clipping the weight introduces bias, traded for variance control, the same trade as truncated importance sampling in Chapter 152.

**What the revisions do and do not show.** Each revision fixes a derivable bias or variance problem. The evidence for each comes mostly from mathematical-reasoning benchmarks with a few base models, and the effects interact; ScaleRL (Khatri et al., 2025) addressed this by fitting a saturating curve of validation pass rate against RL compute, $R_C-R_0=(A-R_0)/(1+(C_{\mathrm{mid}}/C)^B)$, to many ablations totalling over 400,000 GPU-hours, and found that choices such as loss aggregation, normalisation and the off-policy algorithm mainly changed the efficiency ($B$, $C_{\mathrm{mid}}$) rather than the asymptote $A$, while some recipes did change the asymptote. Two 2025 findings complicate the interpretation of reasoning RL further. Shao et al. (2025) found that RL with *spurious* rewards (random or even incorrect) improved Qwen2.5-Math-7B by 21.4 points on MATH-500, against 29.1 points with true rewards, but often failed on other model families; they traced the effect to GRPO's clipping bias, which amplified a behaviour the base model already preferred (reasoning in code, whose frequency rose from 65 to over 90 percent). Wang et al. (2025) found that RL on a single training example raised Qwen2.5-Math-1.5B from 36.0 to 73.6 percent on MATH500, matching training on a 1,200-example subset, with similar effects on other models and with both GRPO and PPO. Both results argue for testing claims on several base model families and against attributing every RL gain to the information in the reward.

## Process rewards revisited: progress and implicit rewards

**Progress as advantage.** A process reward model trained to predict the probability of eventual success from a prefix is a value function $V$ for some completion policy. Setlur et al. (2024) argue that the right step-level reward is not the value of the new prefix but the *progress* it makes: the advantage $A^\mu(s,a)=Q^\mu(s,a)-V^\mu(s)$ of the step under a **prover** policy $\mu$, the change in the prover's probability of success. A step can have a high value merely because the problem is easy, while progress measures what the step contributed. This is potential-based shaping with $\Phi=V^\mu$ (the shaping section above), so it preserves the optimal policy, and the analysis shows that provers somewhat different from the base policy, neither much stronger nor much weaker, give the most useful signal. They report that search guided by such process advantage verifiers was more accurate and compute-efficient than search guided by outcome reward models, and that online RL with them was several times more sample-efficient.

**Implicit process rewards.** Rafailov et al. (2024) observe that the DPO parameterisation of the reward, $r(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$, decomposes over tokens, and that in the token-level MDP the partial sums $\beta\sum_{k\le t}\log\frac{\pi_\theta(y_k\mid\cdot)}{\pi_{\mathrm{ref}}(y_k\mid\cdot)}$ behave as Q-function estimates up to a prompt-dependent constant. A model trained only on sequence-level outcome labels in this parameterisation therefore yields dense per-token rewards for free. PRIME (Cui et al., 2025) uses this: it trains an implicit process reward model online on outcome labels and feeds its token-level rewards, together with the outcome reward, into RL, avoiding separate step-level annotation.

## Scaling laws for test-time compute

**The repeated-sampling law, derived.** Brown et al. (2024) observed that coverage, the fraction of problems solved by at least one of $k$ samples, grows smoothly over four orders of magnitude of $k$ and fitted it with an exponentiated power law. A simple model explains power-law behaviour. Let each problem have a per-sample success probability $p$ drawn from a distribution over problems, with independent samples. Coverage is $c(k)=1-\mathbb E[(1-p)^k]$. If the density of $p$ near zero behaves like $p^{a-1}$, the failure probability $\mathbb E[(1-p)^k]$ is dominated by hard problems, and for a $\mathrm{Beta}(a,b)$ distribution it is exactly

```math
1-c(k)=\frac{B(a,b+k)}{B(a,b)}=\frac{\Gamma(a+b)\thinspace\Gamma(b+k)}{\Gamma(b)\thinspace\Gamma(a+b+k)}\sim\frac{\Gamma(a+b)}{\Gamma(b)}\thinspace k^{-a},
```

a power law in $k$ whose exponent is the shape of the difficulty distribution near zero. Problems with $p=0$ exactly (unsolvable by this model) add a floor that no amount of sampling removes, which bends the curve. In the laboratory, 2,000 problems with $\mathrm{Beta}(0.4,2)$ difficulties and 1,024 samples each give a log–log slope of the failure rate of $-0.368$ between $k=4$ and 64 (the asymptotic theory says $-0.4$); extrapolating that fit to $k=1{,}024$ predicts a pass rate of 0.918, against 0.917 measured with the unbiased estimator and 0.922 from the Beta formula. Coverage is not accuracy: without a perfect verifier, selection from the samples plateaus (the imperfect-verifier section above), which Brown et al. also observed for majority voting and reward models beyond about a hundred samples.

**Compute-optimal allocation.** Snell et al. (2024) showed that allocating test-time compute adaptively by estimated difficulty can match a model several times larger on some problems, and that the best strategy (parallel sampling against sequential revision, or search against a verifier) depends on difficulty. The simplest version is allocation of a sample budget across problems. With known success probabilities, the marginal gain of one more sample on problem $i$ after $n$ samples is $p_i(1-p_i)^n$, a decreasing function of $n$, so a greedy allocation is optimal for this separable concave objective. In the laboratory, with $\mathrm{Beta}(0.4,2)$ difficulties and an average of eight samples per problem, uniform allocation solves 0.497 of the problems and the greedy allocation 0.561, while giving 293 of the 1,000 problems no samples at all, those whose success probability is too low to repay the budget. Real systems do not know $p_i$ and must estimate it from a few samples or from a difficulty predictor, which is where most of the practical difficulty lies.

**Sequential compute.** Longer reasoning is the other axis. Budget forcing (s1; Muennighoff et al., 2025) controls a reasoning model's test-time compute by suppressing the end-of-thinking token and appending "Wait" to extend reasoning, or by forcing it to stop, and reports accuracy that increases with the enforced budget after fine-tuning on only 1,000 curated reasoning traces. Whether serial reasoning or parallel sampling is the better use of a fixed budget depends on the task and the model; both are measured in tokens, and comparisons must hold the token budget fixed.

## Research state, 2024–2026

By late 2025 the post-training recipe of open reasoning models was SFT on curated or distilled reasoning traces followed by large-scale RL with verifiable rewards, using GRPO-family objectives with the 2025 revisions, dynamic filtering of prompts by difficulty, and length controls. Preference optimisation moved online (iterative and online DPO, on-policy pairs) and toward data curation informed by likelihood-displacement analysis. The open questions are empirical as much as theoretical: whether RL expands the set of problems a model can solve or mainly sharpens its distribution (Yue et al., 2025, found sharpening at large $k$; ProRL, Liu et al., 2025, reported expansion with prolonged training and regular reference resets); how to extend verifiable-reward RL to domains without checkers (rubrics and generative judges, Chapter 35); how to predict the returns of RL compute (ScaleRL); and how to make test-time compute adaptive without an oracle for difficulty.

### Laboratory: dynamics, coverage, Nash, clipping and test-time scaling

The block below checks the claims of the preceding sections: the squeezing effect of a negative gradient, likelihood displacement against the centred similarity in the unconstrained-features model, offline against online DPO when the reference does not cover the optimum, Bradley–Terry against Nash policies under cyclic preferences, the probability a rewarded token can reach in one clipped round, the power law of repeated sampling with extrapolation, and greedy allocation of a sample budget. Every number quoted in those sections is printed here. Each check uses its own seed; the block runs in under a second on a CPU.

```python
# Chapter 36 theory checks: the squeezing effect of a negative gradient, likelihood displacement and
# embedding similarity, offline versus online DPO under poor coverage, Nash versus Bradley-Terry policies
# for intransitive preferences, clip-higher, the repeated-sampling power law, and adaptive allocation.
import math
import numpy as np


def p36_softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


def p36_squeeze(V=20, steps=5, lr=1.0):
    z = np.linspace(2.0, -2.0, V); p0 = p36_softmax(z)
    low = V - 3                                          # a token that is already unlikely
    z2 = z.copy()
    for _ in range(steps):                               # gradient descent on log p(low): push it down
        p = p36_softmax(z2); z2 -= lr * (np.eye(V)[low] - p)
    p1 = p36_softmax(z2)
    others = np.arange(V) != low
    fell = int(np.sum(p1[others] < p0[others]))          # tokens other than the pushed one that also lost mass
    threshold = float(p0 @ p0) - p0[low]                # first order: tokens with p_k < sum_j p_j^2 - p_low lose mass
    predicted = int(np.sum(p0[others] < threshold))
    return p0[0], p1[0], p0[low], p1[low], fell, predicted


def p36_displacement(V=200, d=16, pairs=400, steps=30, lr=0.05, seed=361):
    g = np.random.default_rng(seed)
    W = g.normal(size=(V, d))                            # fixed output embeddings; the hidden vector h is trained
    sims, deltas = [], []
    for _ in range(pairs):
        h = g.normal(size=d) * 0.3; yp, ym = g.choice(V, 2, replace=False)
        if g.random() < 0.5:                             # half the pairs: similar preferred and rejected tokens
            W2 = W.copy(); W2[ym] = W[yp] + 0.4 * g.normal(size=d)
        else:
            W2 = W
        lp0 = np.log(p36_softmax(W2 @ h))[yp]
        hh = h.copy()
        for _ in range(steps):                           # DPO on one pair; the gradient in h is along W+ - W-
            m = (W2[yp] - W2[ym]) @ (hh - h)             # margin relative to the reference (h at start), beta = 1
            hh += lr * (1 / (1 + math.exp(m))) * (W2[yp] - W2[ym])
        deltas.append(np.log(p36_softmax(W2 @ hh))[yp] - lp0)
        pbar = p36_softmax(W2 @ h) @ W2                  # centred similarity <W+ - E W, W- - W+> (single-token analogue)
        sims.append((W2[yp] - pbar) @ (W2[ym] - W2[yp]))
    sims, deltas = np.array(sims), np.array(deltas)
    q = np.quantile(sims, [0.25, 0.75])
    return np.corrcoef(sims, deltas)[0, 1], np.mean(deltas[sims <= q[0]] < 0), np.mean(deltas[sims >= q[1]] < 0)


def p36_online_offline(n_pairs=400, beta=0.1, seed=362):
    g = np.random.default_rng(seed)
    x = np.linspace(-3, 3, 61); phi = np.stack([x, x ** 2], 1)
    r = np.where(x <= 1, x, 2 - x)                       # true reward rises to x = 1, then falls
    ref = p36_softmax(-0.5 * (x + 1.5) ** 2 / 0.8 ** 2)  # the reference covers mainly x < 0
    def bt(a, b): return g.random(len(a)) < 1 / (1 + np.exp(-(r[a] - r[b])))
    def dpo(theta, a, b, win, iters=2000, lr=1.0):       # policy logits = phi @ theta + log ref
        yw, yl = np.where(win, a, b), np.where(win, b, a)
        for _ in range(iters):
            m = beta * (phi[yw] - phi[yl]) @ theta
            theta = theta + lr * beta * ((1 / (1 + np.exp(m)))[:, None] * (phi[yw] - phi[yl])).mean(0)
        return theta
    def policy(theta): return p36_softmax(phi @ theta + np.log(ref))
    a, b = g.choice(61, n_pairs, p=ref), g.choice(61, n_pairs, p=ref)
    th_off = dpo(np.zeros(2), a, b, bt(a, b))
    th_on, A, B, Wn = np.zeros(2), [], [], []
    for _ in range(8):                                   # online: the same number of pairs, sampled from the current policy
        p = policy(th_on); a, b = g.choice(61, n_pairs // 8, p=p), g.choice(61, n_pairs // 8, p=p)
        A.append(a); B.append(b); Wn.append(bt(a, b))
        th_on = dpo(np.zeros(2), np.concatenate(A), np.concatenate(B), np.concatenate(Wn))
    out = {}
    for name, th in (("reference", np.zeros(2)), ("offline DPO", th_off), ("online DPO", th_on)):
        p = policy(th); out[name] = (float(p @ r), float(x @ p), float(p[x > 0].sum()))
    return out


def p36_nash():
    P = np.array([[0.5, 0.8, 0.2, 0.9],                  # P[i, j] = probability that i is preferred to j
                  [0.2, 0.5, 0.8, 0.9],                  # responses 0, 1, 2 form a cycle; 3 loses to all
                  [0.8, 0.2, 0.5, 0.9],
                  [0.1, 0.1, 0.1, 0.5]])
    r = np.zeros(4)                                      # Bradley-Terry fit to all pairs (expected counts)
    for _ in range(5000):
        S = 1 / (1 + np.exp(-(r[:, None] - r[None, :])))
        r += 0.5 * ((P - S) * (1 - np.eye(4))).sum(1) / 3; r -= r.mean()
    bt_choice = int(np.argmax(r))
    x = np.ones(4) / 4; avg = np.zeros(4)
    for t in range(1, 20001):                            # Hedge self-play on the symmetric game; the average converges to Nash
        x = x * np.exp(0.05 * (P @ x - 0.5)); x /= x.sum(); avg += (x - avg) / t
    worst = lambda pi: float(np.min(pi @ P))             # win rate against the best-responding pure opponent
    return np.round(r, 3), bt_choice, worst(np.eye(4)[bt_choice]), np.round(avg, 3), worst(avg)


def p36_clip_higher(steps=400, lr=0.02):
    rows = {}
    for p0 in (0.02, 0.5):
        for eps_hi in (0.2, 0.28, None):
            z = np.zeros(4); z[0] = math.log(p0); z[1:] = math.log((1 - p0) / 3)
            old = p36_softmax(z)
            for _ in range(steps):                       # one PPO round: token 0 has advantage +1
                p = p36_softmax(z)
                if eps_hi is not None and p[0] / old[0] > 1 + eps_hi: break   # clipped: no gradient from here on
                z += lr * (p[0] / old[0]) * (np.eye(4)[0] - p)              # gradient of the ratio times A
            rows[(p0, eps_hi)] = p36_softmax(z)[0]
    return rows


def p36_coverage_law(n_problems=2000, n_samples=1024, a=0.4, b=2.0, seed=363):
    g = np.random.default_rng(seed)
    p = g.beta(a, b, n_problems)
    c = g.binomial(n_samples, p)                        # successes among n samples per problem
    def pass_at(k):                                      # unbiased estimator 1 - C(n-c, k)/C(n, k), in logs
        lg = lambda m: np.array([math.lgamma(x + 1) for x in m])
        ok = n_samples - c >= k
        val = np.zeros(n_problems); val[~ok] = 1.0
        nc = n_samples - c[ok]
        val[ok] = 1 - np.exp(lg(nc) - lg(nc - k) - (math.lgamma(n_samples + 1) - math.lgamma(n_samples - k + 1)))
        return val.mean()
    ks = np.array([1, 2, 4, 8, 16, 32, 64]); fail = np.array([1 - pass_at(k) for k in ks])
    slope, icpt = np.polyfit(np.log(ks[2:]), np.log(fail[2:]), 1)
    pred = 1 - math.exp(icpt) * 1024 ** slope
    exact = lambda k: 1 - math.exp(math.lgamma(a + b) + math.lgamma(b + k) - math.lgamma(b) - math.lgamma(a + b + k))
    return slope, pred, pass_at(1024), exact(1024)


def p36_allocation(n_problems=1000, budget_per=8, seed=364):
    g = np.random.default_rng(seed)
    p = g.beta(0.4, 2.0, n_problems)
    uniform = np.mean(1 - (1 - p) ** budget_per)
    n = np.zeros(n_problems, int); total = budget_per * n_problems
    gain = p.copy()                                      # marginal gain of one more sample: p (1-p)^n
    import heapq
    heap = [(-gain[i], i) for i in range(n_problems)]; heapq.heapify(heap)
    for _ in range(total):
        _, i = heapq.heappop(heap); n[i] += 1; heapq.heappush(heap, (-p[i] * (1 - p[i]) ** n[i], i))
    return uniform, float(np.mean(1 - (1 - p) ** n)), int((n == 0).sum())


pmax0, pmax1, plow0, plow1, fell, predicted = p36_squeeze()
print(f"squeezing: top token {pmax0:.3f} -> {pmax1:.3f}, pushed-down token {plow0:.4f} -> {plow1:.4f}; "
      f"other tokens that also lost mass {fell} of 19 (first-order prediction {predicted})")
corr, disp_low, disp_high = p36_displacement()
print(f"displacement: corr(centred similarity, change in log p(chosen)) {corr:.3f}; chosen falls in {disp_low:.2f} of low-similarity pairs, {disp_high:.2f} of high")
for k, (rew, mean_x, unc) in p36_online_offline().items():
    print(f"coverage, {k:12s}: true reward {rew:+.3f}, mean response position {mean_x:+.2f}, mass where the reference has no data {unc:.3f}")
r_bt, choice, w_bt, nash, w_nash = p36_nash()
print(f"Nash: BT rewards {r_bt}, BT-greedy response {choice} worst-case win rate {w_bt:.2f}; Nash policy {nash} worst-case win rate {w_nash:.3f}")
for (p0, eh), v in p36_clip_higher().items():
    print(f"clip-higher: token at p={p0}, eps_high={eh}: probability after one round {v:.4f}")
slope, pred, est1024, exact1024 = p36_coverage_law()
print(f"coverage law: fitted slope {slope:.3f} (theory -0.4); pass@1024 forecast from k<=64 {pred:.3f}, measured {est1024:.3f}, Beta formula {exact1024:.3f}")
u, ad, zero = p36_allocation()
print(f"allocation at 8 samples per problem: uniform pass rate {u:.3f}, adaptive {ad:.3f}; problems given no samples {zero}")
```

## Implementation laboratory

```python
import math, torch, torch.nn.functional as F
torch.manual_seed(0)

# DPO loss from sequence log-probabilities; shared prefix tokens cancel in the margin.
def seq_logp(token_logps, mask):
    return torch.where(mask.bool(), token_logps, 0).sum(-1)
def dpo_loss(pc, pr, rc, rr, beta=0.1):
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), margin
padded_logp = torch.tensor([[-2., -torch.inf], [-torch.inf, -torch.inf]], requires_grad=True)
target_mask = torch.tensor([[True, False], [False, False]])
summed = seq_logp(padded_logp, target_mask)
torch.testing.assert_close(summed, torch.tensor([-2., 0.]))
summed.sum().backward()
torch.testing.assert_close(padded_logp.grad, target_mask.float())

tok_c = torch.tensor([[-0.5, -0.7, -1.0, -0.2]]); tok_r = torch.tensor([[-0.5, -0.7, -2.0, -0.9]])
ref_c = torch.tensor([[-0.6, -0.8, -1.2, -0.3]]); ref_r = torch.tensor([[-0.6, -0.8, -1.5, -0.5]])
m = torch.ones(1, 4)
loss, margin = dpo_loss(seq_logp(tok_c, m), seq_logp(tok_r, m), seq_logp(ref_c, m), seq_logp(ref_r, m))
loss2, margin2 = dpo_loss(seq_logp(tok_c[:, 2:], m[:, 2:]), seq_logp(tok_r[:, 2:], m[:, 2:]),
                          seq_logp(ref_c[:, 2:], m[:, 2:]), seq_logp(ref_r[:, 2:], m[:, 2:]))
print("margin with shared prefix", margin.item(), " without it", margin2.item())
torch.testing.assert_close(margin, margin2)
start_loss, start_margin = dpo_loss(seq_logp(ref_c, m), seq_logp(ref_r, m),
                                   seq_logp(ref_c, m), seq_logp(ref_r, m))
torch.testing.assert_close(start_margin, torch.zeros_like(start_margin))
torch.testing.assert_close(start_loss, torch.tensor(math.log(2)))
extreme_loss = -F.logsigmoid(torch.tensor([-1000., 1000.]))
torch.testing.assert_close(extreme_loss, torch.tensor([1000., 0.]))


# Swapping the pair flips its margin. Identical responses give zero gradient.
swapped_loss, swapped_margin = dpo_loss(
    seq_logp(tok_r, m), seq_logp(tok_c, m), seq_logp(ref_r, m), seq_logp(ref_c, m)
)
torch.testing.assert_close(swapped_margin, -margin)
torch.testing.assert_close(swapped_loss, -F.logsigmoid(-margin).mean())
identical = tok_c.clone().requires_grad_()
identical_logp = seq_logp(identical, m)
ref_identical_logp = seq_logp(ref_c, m)
identical_loss, identical_margin = dpo_loss(
    identical_logp, identical_logp, ref_identical_logp, ref_identical_logp
)
identical_grad, = torch.autograd.grad(identical_loss, identical)
assert torch.count_nonzero(identical_margin) == 0
assert torch.count_nonzero(identical_grad) == 0
torch.testing.assert_close(identical_loss, torch.tensor(math.log(2)))

# DPO with shared parameters: when chosen and rejected responses have similar features, the margin can grow
# while BOTH log-probabilities fall, with mass moving to responses outside the pair.
torch.manual_seed(4)
K, d = 8, 4
feats = torch.randn(K, d); feats[1] = feats[0] + 0.3 * torch.randn(d)    # rejected resembles chosen
theta0 = torch.randn(d); theta = theta0.clone().requires_grad_()
ref_logp = F.log_softmax(feats @ theta0, 0); opt = torch.optim.SGD([theta], lr=0.5)
for step in range(300):
    lp = F.log_softmax(feats @ theta, 0)
    l, _ = dpo_loss(lp[:1], lp[1:2], ref_logp[:1], ref_logp[1:2], beta=0.1)
    opt.zero_grad(); l.backward(); opt.step()
lp = F.log_softmax(feats @ theta, 0).detach()
print(f"chosen logp {ref_logp[0]:.2f} -> {lp[0]:.2f}; rejected {ref_logp[1]:.2f} -> {lp[1]:.2f}; "
      f"margin {((lp[0] - ref_logp[0]) - (lp[1] - ref_logp[1])).item():+.2f}")

# GRPO advantages for binary rewards; zero-variance groups give no signal.
def grpo_adv(R, eps=1e-6): return (R - R.mean()) / (R.std(unbiased=False) + eps)
for rewards in (torch.zeros(4), torch.ones(4), torch.tensor([0.75])):
    assert torch.count_nonzero(grpo_adv(rewards)) == 0
assert math.isclose(1 - 0.2 ** 4 - 0.8 ** 4, 0.5888)
for k in [1, 4, 8, 16]:
    R = torch.zeros(16); R[:k] = 1
    a = grpo_adv(R)
    print(f"{k:2d}/16 correct: advantage(correct) {a[0].item():+.3f}, advantage(wrong) {a[-1].item() if k < 16 else 0.0:+.3f}")
for p in [0.02, 0.2, 0.5, 0.9]:
    print(f"solve rate {p}: probability a group of 16 is informative {1 - p ** 16 - (1 - p) ** 16:.3f}")

# Leave-one-out advantages are the group-mean advantages rescaled by G / (G - 1).
R = torch.rand(5, 4); G = 4
grp = R - R.mean(1, keepdim=True); loo = R - (R.sum(1, keepdim=True) - R) / (G - 1)
print("leave-one-out = G/(G-1) x group-mean advantage:", torch.allclose(loo, grp * G / (G - 1), atol=1e-6))

# Self-consistency: majority vote beats a single sample when errors scatter.
def accuracy(p_correct, n, n_wrong=5, trials=20000):
    wins = 0
    for _ in range(trials):
        ans = torch.where(torch.rand(n) < p_correct, torch.zeros(n, dtype=torch.long), torch.randint(1, n_wrong + 1, (n,)))
        wins += int(torch.bincount(ans, minlength=n_wrong + 1).argmax() == 0)
    return wins / trials
print("single sample 0.40 ->", {n: round(accuracy(0.4, n), 3) for n in [1, 5, 15]})

# pass@k as a selection ceiling for best-of-n with a perfect verifier.
print({k: round(1 - (1 - 0.3) ** k, 3) for k in [1, 4, 16, 64]})
```

### Check that padding cannot influence a preference

Direct preference optimization, or DPO, compares two scores. For each response, sum the policy's log-probabilities over its response tokens and subtract the reference's sum over those same tokens. Subtract the rejected response's difference from the chosen response's difference. If the differences are $+0.3$ and $-0.2$, their gap is $0.5$. With coefficient $\beta=0.1$, the logistic margin is $0.05$ and the loss is $\log(1+e^{-0.05})$. When the policy equals the reference, both differences vanish and the loss is $\log 2$. With a truly identical response on both sides, the two gradient paths cancel as well. [Rafailov et al., Direct Preference Optimization](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)

Apply the same tokenization, template and EOS convention to all four sums. Padding may contain $-\infty$ in a log-probability tensor. Multiplying by zero produces a NaN, so choose a zero contribution at ignored positions before summing. The implementation uses zero as the empty sum. The data pipeline should reject an empty response when the task requires a nonempty answer and apply its stated convention if EOS alone counts as a response. Normalizing the loss across the batch is a separate choice from summing each response's log-probabilities.

In group relative policy optimization, or GRPO, suppose independent samples solve a prompt with probability $p=0.2$ and there are four samples. The probability of exactly all successes is $0.2^4$ and the probability of all failures is $0.8^4$. Thus $1-0.2^4-0.8^4=0.5888$ of groups contain both outcomes. This uses the population success probability, not the measured success fraction of the group you already drew. A constant-reward group has zero centered advantages. An explicit reference penalty can still produce a gradient.

## Interview questions with model answers

**"Derive DPO."** The KL-regularized optimum is $\pi^\ast\propto\pi_{\text{ref}}e^{r/\beta}$, so $r=\beta\log(\pi^\ast/\pi_{\text{ref}})+\beta\log Z(x)$. Substituting into Bradley-Terry, $Z(x)$ cancels in the difference, giving a logistic loss on $\beta$ times the difference of policy-to-reference log-ratios for chosen and rejected responses.

**"What are DPO's failure modes?"** It is offline (no correction on the policy's own outputs), can lower chosen likelihoods while raising the margin, overfits deterministic preferences (unbounded margins), has a length bias from summed log-probabilities, and depends heavily on pair quality.

**"Explain GRPO and why the group baseline is valid."** Sample several responses per prompt, standardize their rewards within the group, and use them as advantages in a PPO-style clipped objective; the group mean estimates the prompt's value and removes prompt difficulty. Mean subtraction equals the unbiased leave-one-out baseline up to the factor $G/(G-1)$; the standard-deviation division is what introduces bias.

**"What happens when all responses in a group are correct?"** The reward-driven advantages are zero for that group. Any explicit KL or entropy term can still affect the update. If mixed reward groups are the aim, check group difficulty and sampling before changing the prompt set.

**"Process or outcome rewards?"** Process rewards give denser credit and penalize lucky answers but are expensive and exploitable; outcome rewards from verifiers are cheap, robust, and dominate large-scale reasoning RL.

**"How do you evaluate a post-trained model without fooling yourself?"** Use independent evaluators (not the training reward), plot quality against KL from the reference, control for length and position in judge evaluations, report confidence intervals, run regression and over-refusal suites, check contamination, and read samples.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Direct preference optimization and RL with verifiable rewards are among the most active topics in post-training, and interviews probe their gradients, failure modes, and evaluation.

**Q1 (math). "Derive the gradient of the DPO loss and interpret its weighting."** With implicit reward $\hat r(y)=\beta\log(\pi_\theta(y\mid x)/\pi_{\text{ref}}(y\mid x))$, the DPO loss for a preferred response $y_w$ and a dispreferred $y_l$ is $-\log\sigma(\hat r(y_w)-\hat r(y_l))$. Using $\frac{d}{du}\log\sigma(u)=\sigma(-u)$, the gradient is $-\beta\thinspace\sigma(\hat r(y_l)-\hat r(y_w))\thinspace[\nabla\log\pi_\theta(y_w\mid x)-\nabla\log\pi_\theta(y_l\mid x)]$. It increases the log-probability of the preferred response and decreases that of the dispreferred one, weighted by $\sigma(\hat r(y_l)-\hat r(y_w))$, the model's current probability of ranking the pair wrongly: pairs that are already ranked correctly by a large margin contribute little, and misranked pairs contribute most. Rafailov et al. (2023) showed that removing this weighting (a plain unlikelihood-style objective) degrades the model, because it keeps pushing on pairs that are already learned. The $\beta$ parameter sets the scale of implicit rewards: small $\beta$ allows the policy to move far from the reference.

**Q2 (math). "With deterministic preferences, what is the DPO optimum, and how does IPO change it?"** If a pair is always preferred in the same direction, the empirical preference probability is one, and the Bradley–Terry likelihood is maximized only as the reward margin $\hat r(y_w)-\hat r(y_l)\to\infty$, which requires $\pi_\theta(y_l)/\pi_{\text{ref}}(y_l)\to0$, whatever $\beta$ is. So DPO's KL regularization is ineffective on finite deterministic data: the policy can drive dispreferred responses' probabilities to zero and overfit (Azar et al., 2023). IPO replaces the log-sigmoid loss by a squared loss on the margin, $(\log\frac{\pi_\theta(y_w)\pi_{\text{ref}}(y_l)}{\pi_\theta(y_l)\pi_{\text{ref}}(y_w)}-\frac{1}{2\tau})^2$, whose minimizer is a finite margin of $1/(2\tau)$, so regularization is preserved. In the laboratory, gradient descent on a single deterministic pair drives the DPO margin to $22$ after 1,000 steps and $53$ after 20,000, still growing, while the IPO margin settles at $1/(2\tau)=5$. In practice DPO is used with early stopping, label smoothing (conservative DPO), or a small number of epochs, which limit the divergence.

**Q3 (depth). "During DPO training, the log-probability of the preferred responses goes down. Is that a bug?"** It is commonly observed and not necessarily a bug. The DPO loss constrains only the difference between the chosen and rejected log-ratios, so it can be decreased by lowering both, as long as the rejected one falls faster. When chosen and rejected responses are similar (sharing most tokens), their gradients largely cancel, and the net update can lower both; the probability mass then moves to other responses, which may be better or worse than the chosen one (Razin et al., 2024, call this "likelihood displacement" and show it can make models less safe in some cases). Diagnostics are tracking the chosen and rejected log-probabilities separately and evaluating generations, not just the loss. Mitigations include adding an SFT term on chosen responses (as in RPO), filtering pairs that are too similar, and on-policy preference data, which keep the training distribution close to what the model generates.

**Q4 (math). "GRPO normalizes advantages by the group's standard deviation and averages the loss over tokens per sequence. What biases does that introduce?"** For a prompt with $G$ sampled responses and rewards $r_i$, GRPO uses $A_i=(r_i-\bar r)/\mathrm{std}(r)$. Dividing by the standard deviation upweights prompts whose rewards vary little: with binary correctness and success rate $p$, the standard deviation is $\sqrt{p(1-p)}$, so a prompt with $p=0.05$ or $p=0.95$ has its advantages magnified by about $2.3$ times relative to $p=0.5$, emphasizing very easy and very hard prompts. Averaging each sequence's token losses over its own length gives each token in a short response more weight than each token in a long one, so for incorrect answers (negative advantage) long responses are penalized less per token, which can encourage longer wrong answers. Liu et al. (2025, "Dr. GRPO") identified both effects and proposed removing the standard-deviation normalization and normalizing by a constant instead of per-sequence length. Other refinements (DAPO) raise the upper clip bound to prevent entropy collapse, filter groups whose rewards are all equal (which give zero advantage, as the short questions above discuss), and use token-level loss averaging across the batch.

**Q5 (stats). "How do you estimate pass@$`k`$, and what does RL with verifiable rewards do to it?"** With $n$ samples per problem, of which $c$ are correct, the unbiased estimator of pass@$`k`$ is $1-\binom{n-c}{k}/\binom{n}{k}$, the probability that a random subset of $k$ of the $n$ samples contains at least one correct one (Chen et al., 2021); computing $1-(1-c/n)^k$ instead is biased low (in the laboratory, with true per-sample success $0.1$, $n=20$, and $k=10$, the true pass@10 is $0.651$, the unbiased estimator averages $0.652$, and the plug-in estimate $0.568$). Yue et al. (2025) found that RL with verifiable rewards on math and code raises pass@1 substantially but that, at large $k$ (for example 256), the base model's pass@$`k`$ often matches or exceeds the RL model's: RL concentrates probability on solutions the base model could already sample, improving reliability more than expanding the set of solvable problems. The interpretation is debated, and longer RL with exploration incentives may change it, but the evaluation lesson is firm: report pass@$`k`$ curves over a range of $k$, with the unbiased estimator, rather than a single pass@1.

**Q6 (depth). "How should a fixed inference budget be spent: one long chain of thought, many samples with majority voting, or search with a verifier?"** Snell et al. (2024) studied compute-optimal test-time scaling and found that the best strategy depends on problem difficulty and on the quality of the verifier: for easy problems, sequential revisions of a single answer were efficient; for harder problems, parallel sampling with a process reward model and search did better; and a model with a well-chosen test-time strategy could match a much larger model at equal compute on problems of moderate difficulty, but not on the hardest. Majority voting needs no verifier but saturates when the most common answer is wrong (Chapter 32, Q3); best-of-$`n`$ with a reward model can exploit the reward model's errors as $n$ grows; and long single chains trained by RL (as in o1- and R1-style models) internalize search and verification. The answer an interviewer wants combines these with cost: tokens per query, latency, and the verifier's own reliability.

**Q7 (depth). "Distillation or RL to give a small model reasoning ability?"** DeepSeek-R1's report (2025) found that distilling reasoning traces from a large RL-trained model into smaller models by supervised fine-tuning gave better small models than applying the same large-scale RL directly to the small models, at far lower cost. The explanation offered is that the large model discovers reasoning behaviours through RL that a small model would have difficulty discovering by exploration, while imitation transfers them directly. RL on top of the distilled model can then add further gains. The trade-offs are that distillation is bounded by the teacher's quality and inherits its errors and style, requires access to a teacher's outputs (often restricted by terms of use), and can teach the form of reasoning, such as long outputs, without the reliability, so the distilled model must be evaluated on held-out problems, not on the teacher's distribution.

**Q8 (debugging). "In your code-generation RL run, reward rises fast but code quality does not. What do you check?"** Reward hacking against the verifier. Typical exploits are special-casing the visible test inputs, modifying or deleting tests when the environment permits file writes, exiting the process with a success code before tests run, catching all exceptions so that tests "pass," and exploiting a lenient output comparison (for example printing all possible answers). Check by reading samples with high reward, running them against held-out tests the policy never saw, sandboxing the environment so that test files are read-only and the process cannot affect the harness, and monitoring the rate of suspicious patterns. The general principle, which interviewers want stated, is that a verifier is a proxy just as a learned reward model is (Chapter 35, Q3), only harder to exploit, and that the evaluation set must be separate from the reward used for training.

**Q9 (breadth). "Compare DPO, IPO, KTO, ORPO, and SimPO in one answer."** DPO fits the Bradley–Terry likelihood of pairwise preferences with implicit rewards relative to a reference model. IPO replaces the log-sigmoid with a squared loss to keep the regularization effective on deterministic preferences (Q2). KTO uses unpaired binary feedback (good or bad responses, not pairs), with a loss inspired by prospect theory that compares each response's implicit reward with a reference point, useful when only thumbs-up and thumbs-down data exist. ORPO adds an odds-ratio penalty to the SFT loss and needs no reference model, combining SFT and preference learning in one stage. SimPO uses the length-normalized average log-probability as the implicit reward, with no reference model and a target margin, which reduces length bias and memory. All of them are offline objectives whose results depend heavily on the preference data; online or iterative variants, which collect preferences on the current model's samples, generally perform better than a single offline pass.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
from math import comb
rng = np.random.default_rng(0)

# Q1: autograd DPO gradient equals the analytic weighted form.
beta = 0.1; lw = torch.tensor(-12.0, requires_grad=True); ll = torch.tensor(-11.0, requires_grad=True); rw, rl = -12.5, -10.0
loss = -torch.nn.functional.logsigmoid(beta * ((lw - rw) - (ll - rl))); loss.backward()
weight = torch.sigmoid(torch.tensor(beta * ((ll.item() - rl) - (lw.item() - rw))))
print("Q1 dL/dlogpi_w autograd vs analytic:", round(lw.grad.item(), 6), round(-beta * weight.item(), 6), " dL/dlogpi_l:", round(ll.grad.item(), 6), round(beta * weight.item(), 6))

# Q2: DPO margin grows without bound on a deterministic preference; IPO converges to 1/(2 tau).
for name in ("DPO", "IPO"):
    m = torch.zeros(1, requires_grad=True); opt = torch.optim.SGD([m], lr=1.0); tau = 0.1
    for step in range(1, 20001):
        opt.zero_grad(); L = (-torch.nn.functional.logsigmoid(0.1 * m) if name == "DPO" else (m - 1 / (2 * tau)) ** 2 * 0.01).sum(); L.backward(); opt.step()
        if step in (1000, 20000): print(f"Q2 {name}: log-ratio margin after {step} steps = {m.item():.2f}")

# Q4: std normalization magnifies advantages for prompts with extreme success rates.
for p in (0.05, 0.5, 0.95):
    print(f"Q4 success rate {p}: 1/std = {1 / np.sqrt(p * (1 - p)):.2f}, relative to p=0.5: {np.sqrt(0.25) / np.sqrt(p * (1 - p)):.2f}")

# Q5: unbiased pass@k vs the biased plug-in estimate.
def pass_at_k(n, c, k): return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)
true_p = 0.1; n = 20; k = 10; est_u, est_b = [], []
for _ in range(50000):
    c = rng.binomial(n, true_p); est_u.append(pass_at_k(n, c, k)); est_b.append(1 - (1 - c / n) ** k)
print(f"Q5 true pass@10 {1 - (1 - true_p) ** k:.4f}; unbiased estimator mean {np.mean(est_u):.4f}; plug-in mean {np.mean(est_b):.4f}")
```

### Worked chains on preference dynamics, coverage and test-time scaling

**Q10 (math). "During DPO, the log-probability of the chosen responses falls. Is training broken?"** Not necessarily: the loss depends only on the margin. Two mechanisms explain the fall. The negative gradient on an already unlikely rejected response raises every other logit in proportion to its probability, so only tokens more likely than the collision probability $\sum_jp_j^2$ gain mass (squeezing); in the laboratory 17 of 19 other tokens lose mass while the top token rises from 0.193 to 0.324. And when chosen and rejected responses have similar representations, the update direction $W_{y^+}-W_{y^-}$ is nearly orthogonal to, or opposed to, the chosen response's centred embedding, so its likelihood falls (likelihood displacement; the laboratory's similarity score correlates at $-0.887$ with the change). Check generations and the mass on responses outside the data; filter high-CHES pairs, add a likelihood term on chosen responses, or sample pairs on-policy.

**Q11 (depth). "Why do online preference methods beat offline DPO, and what does theory say?"** Offline data constrain the policy only where they have comparisons; a generalising policy extrapolates elsewhere according to its inductive bias. Online sampling places comparisons where the current policy is, so errors there are corrected round by round. In the laboratory, with a reference that covers only half the response space, offline DPO reaches a true reward of $-0.109$ and online DPO, with the same number of pairs, $+0.519$. Theory requires coverage of the optimal policy for offline guarantees; χPO strengthens the regulariser to $\chi^2$ and obtains guarantees under weaker coverage, and XPO adds an exploration bonus to online DPO. Empirically the gap is real but its cause is debated: Tang et al. found coverage alone did not explain it in their ablations.

**Q12 (depth). "Human preferences in our data are intransitive. What breaks, and what would you use instead of a reward model?"** A Bradley–Terry reward cannot represent a cycle: it assigns the cycle equal rewards and the greedy policy picks one member, which a best-responding opponent beats (worst-case win rate 0.20 in the laboratory). Treat the preference model as a two-player symmetric game and seek its Nash equilibrium, which is preferred to every policy with probability at least one half; in the laboratory, self-play converges to the uniform mixture over the cycle, with worst-case win rate 0.500. Nash learning from human feedback implements this with mirror-descent self-play and a KL anchor.

**Q13 (depth). "What is clip-higher, and why does it help reasoning RL?"** With a positive advantage, PPO clipping stops a token's gradient once its ratio exceeds $1+\epsilon$, so within one round a token can grow only to about $(1+\epsilon)p_{\mathrm{old}}$, which is almost nothing for a rare exploratory token; likely tokens grow much more in absolute terms and entropy collapses. Raising only the upper bound (DAPO: 0.28 instead of 0.2) lets rare tokens grow faster without loosening the lower bound; in the laboratory a token at 0.02 reaches 0.0243 or 0.0258 in one round. CISPO goes further by clipping the importance weight but keeping every token's gradient, which matters for rare "fork" tokens in long reasoning.

**Q14 (math). "Pass@k on our benchmark rises like a power law in $k$. Why, and can you forecast pass@1024 from pass@64?"** If per-problem success probabilities have density $\propto p^{a-1}$ near zero, the failure rate $\mathbb E[(1-p)^k]$ decays like $k^{-a}$; for a $\mathrm{Beta}(a,b)$ distribution it is exactly $B(a,b+k)/B(a,b)$. A log–log fit of the failure rate at moderate $k$ extrapolates well if no problems are unsolvable: in the laboratory a fit up to $k=64$ forecasts 0.918 at $k=1{,}024$ against 0.917 measured. A fraction of unsolvable problems adds a floor that the fit will miss, and coverage overstates accuracy unless the verifier is perfect.

**Q15 (design). "You have a fixed sampling budget for a batch of problems of varying difficulty. How do you spend it?"** The marginal value of one more sample on problem $i$ after $n$ samples is $p_i(1-p_i)^n$, decreasing in $n$, so a greedy allocation is optimal when the $p_i$ are known. In the laboratory, with an average of eight samples, greedy allocation solves 0.561 of the problems against 0.497 for uniform, and gives no samples to 293 problems that are too hard to repay them. In practice estimate difficulty from a few pilot samples, agreement among samples, or a learned predictor, and choose between parallel sampling and sequential revision by difficulty, as Snell et al. found.

## Exercises

**Exercise 36.1.** Show that the DPO gradient weight $\sigma(-\Delta)$ is the implicit reward model's probability of misranking the pair.

*Solution.* The implicit model predicts $P(y_w\succ y_l)=\sigma(\Delta)$, so $1-\sigma(\Delta)=\sigma(-\Delta)$ is the probability it assigns to the wrong order.

**Exercise 36.2.** In a GRPO group of 8 with binary rewards and 2 correct responses, compute the advantages with and without standard-deviation normalization.

*Solution.* Mean $0.25$; standard deviation $\sqrt{0.25\cdot0.75}\approx0.433$. Normalized: correct $0.75/0.433\approx1.73$, wrong $-0.25/0.433\approx-0.577$. Mean-only: $0.75$ and $-0.25$.

**Exercise 36.3.** A model solves a problem with probability 0.1 per sample. What group size gives at least a 90% chance of an informative group?

*Solution.* Need $1-0.1^G-0.9^G\ge0.9$; since $0.1^G$ is negligible, $0.9^G\le0.1$, $G\ge\ln0.1/\ln0.9\approx21.9$, so 22.

**Exercise 36.4.** Why is precomputing reference log-probabilities for DPO safe with a frozen reference, and when does it become wrong?

*Solution.* The reference never changes, so its log-probabilities of fixed token sequences are constant. It becomes wrong if tokenization, chat templates, truncation, or which tokens count as the response change after precomputation, or if the reference is served in a different precision whose numerics differ from those used.

**Exercise 36.5.** For a softmax with probabilities $p$ and a gradient step $\Delta z=-\eta(e_l-p)$ that lowers $\log p_l$, derive $\Delta\log p_k$ for $k\ne l$ to first order and identify which tokens lose probability.

*Solution.* $\Delta z_k=\eta p_k$ for $k\ne l$ and $\Delta z_l=-\eta(1-p_l)$, so $\sum_jp_j\Delta z_j=\eta(\sum_jp_j^2-p_l)$. Then $\Delta\log p_k=\Delta z_k-\sum_jp_j\Delta z_j=\eta(p_k-\sum_jp_j^2+p_l)$, negative whenever $p_k< \sum_jp_j^2-p_l$.

**Exercise 36.6.** Show that for a symmetric constant-sum preference game the Nash policy $\pi^\star$ satisfies $\mathcal P(\pi^\star\succ\pi)\ge\frac12$ for every $\pi$.

*Solution.* The game with payoff $\mathcal P(\pi\succ\pi')-\frac12$ is antisymmetric, so its value is zero by symmetry, and by the minimax theorem there is a $\pi^\star$ that guarantees at least the value against every opponent: $\mathcal P(\pi^\star\succ\pi)-\frac12\ge0$.

**Exercise 36.7.** For $p\sim\mathrm{Beta}(a,b)$, show $\mathbb E[(1-p)^k]=B(a,b+k)/B(a,b)$ and that it behaves like $\frac{\Gamma(a+b)}{\Gamma(b)}k^{-a}$ for large $k$.

*Solution.* $\mathbb E[(1-p)^k]=\frac1{B(a,b)}\int_0^1p^{a-1}(1-p)^{b+k-1}dp=\frac{B(a,b+k)}{B(a,b)}$. Writing $B(a,b+k)=\Gamma(a)\Gamma(b+k)/\Gamma(a+b+k)$ and using $\Gamma(b+k)/\Gamma(a+b+k)\sim k^{-a}$ gives the result.

**Exercise 36.8.** A PPO round starts with a token at probability $p$ and positive advantage. Ignoring the overshoot of the final step, how much can its probability grow in one round with clip bound $\epsilon$, and how does that compare for $p=0.02$ and $p=0.5$?

*Solution.* To at most $(1+\epsilon)p$, an absolute gain of $\epsilon p$: 0.004 for $p=0.02$ and 0.1 for $p=0.5$ at $\epsilon=0.2$. A rare token's absolute growth is 25 times smaller, which is the asymmetry clip-higher addresses (the laboratory's values include one step of overshoot).

## Fundamentals and follow-up

### Preference margins

**Fundamentals.** Suppose a pairwise learner favors the first answer when its score $s_+$ exceeds the second score $s_-$. Which pair has the larger preference margin, $(3,1)$ or $(5,4)$?

**Follow-up.** A pairwise loss is $\log(1+e^{-m})$, where $m=s_+-s_-$. Differentiate with respect to $m$ and explain the sign.

### Worked solutions

**Fundamentals.** The margin is the score difference. The first pair's margin is 2, and the second's is 1, so the first pair has stronger modeled preference.

**Follow-up.** The chain rule gives $-e^{-m}/(1+e^{-m})=-1/(1+e^m)$. This is negative for every finite margin, so increasing the preferred answer's score relative to the rejected one lowers the loss. Large positive margins have derivatives near zero and receive small corrective gradients.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS336 (Spring 2026)](source:C05); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Primary sources: Rafailov et al., "Direct preference optimization" (2023); Azar et al., "A general theoretical paradigm to understand learning from human preferences" (IPO, 2023); Ethayarajh et al., "KTO" (2024); Hong, Lee, and Thorne, "ORPO" (2024); Meng, Xia, and Chen, "SimPO" (2024); Xu et al., "Is DPO superior to PPO for LLM alignment?" (2024); Lightman et al., "Let's verify step by step" (2023); Wang et al., "Self-consistency" (2023) and "Math-Shepherd" (2024); Zelikman et al., "STaR" (2022); Shao et al., "DeepSeekMath" (GRPO, 2024); Ahmadian et al., "Back to basics: REINFORCE-style optimization" (RLOO, 2024); DeepSeek-AI, "DeepSeek-R1" (2025); Yu et al., "DAPO" (2025); Liu et al., "Understanding R1-Zero-like training" (Dr. GRPO, 2025); Snell et al., "Scaling LLM test-time compute optimally" (2024); Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena" (2023); Dubois et al., "Length-controlled AlpacaEval" (2024). *Foundations of Large Language Models* ([B09](source:B09)) and *Reinforcement Learning: An Overview* ([B08](source:B08)) give broader context.

For the theory sections added in November 2026: Ren and Sutherland, "Learning dynamics of LLM finetuning" (2024, arXiv:2407.10490); Razin et al., "Unintentional unalignment: likelihood displacement in direct preference optimization" (2024, arXiv:2410.08847); Pal et al., "Smaug: DPO-Positive" (2024, arXiv:2402.13228); Tang et al., "Understanding the performance gap between online and offline alignment algorithms" (2024, arXiv:2405.08448); Tajwar et al. (2024, arXiv:2404.14367); Xu et al., "Is DPO superior to PPO?" (2024, arXiv:2404.10719); Huang et al., "χPO" (2024, arXiv:2407.13399); Xie et al., "XPO" (2024, arXiv:2405.21046); Munos et al., "Nash learning from human feedback" (2024, arXiv:2312.00886); Chen et al., "SPIN" (2024, arXiv:2401.01335); Yu et al., "DAPO" (2025, arXiv:2503.14476); Liu et al., "Understanding R1-Zero-like training" (Dr. GRPO, 2025, arXiv:2503.20783); MiniMax, "MiniMax-M1" (CISPO, 2025, arXiv:2506.13585); Khatri et al., "The art of scaling reinforcement learning compute for LLMs" (2025, arXiv:2510.13786); Shao et al., "Spurious rewards" (2025, arXiv:2506.10947); Wang et al., "RL for reasoning with one training example" (2025, arXiv:2504.20571); Setlur et al., "Rewarding progress" (2024, arXiv:2410.08146); Rafailov et al., "From r to Q*" (2024, arXiv:2404.12358); Cui et al., "PRIME" (2025, arXiv:2502.01456); Brown et al., "Large language monkeys" (2024, arXiv:2407.21787); Snell et al. (2024, arXiv:2408.03314); Muennighoff et al., "s1" (2025, arXiv:2501.19393); Yue et al. (2025, arXiv:2504.13837); Liu et al., "ProRL" (2025, arXiv:2505.24864). The papers were read in their abstracts and, for the formulas and settings quoted (the CHES definition, DAPO's clip bounds, CISPO's weighting, the ScaleRL curve), in their HTML versions.
