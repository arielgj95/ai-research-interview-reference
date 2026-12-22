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

**The weight in numbers.** Take $\beta=1$. At the start the policy equals the reference, the margin is 0 and the weight is 0.5. In the worked example the margin is $\log1.5$ and the weight has dropped to 0.4. A pair already won with margin $\log9$ has weight 0.1, and a pair lost by the same margin has weight 0.9. The lost pair pulls nine times harder.

**One step by hand.** Let the policy be a softmax over three answers, and start it at the reference probabilities $(0.4,0.2,0.4)$ for the chosen, the rejected and the other answer. The gradient of the loss with respect to the three logits is $-0.5$, $+0.5$ and $0$. A step of size 1 raises the first logit by 0.5 and lowers the second by 0.5. The new probabilities are $(0.559,0.103,0.339)$, the margin is 1 and the loss falls from $\log2=0.693$ to $0.313$. Here the chosen answer did gain probability, because each answer has a logit of its own. The sections on learning dynamics below show how this changes when answers share parameters.

### Practical details

**Sequence log-probabilities.** $\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid x,y_{< t})$ summed over response tokens only, including the end-of-sequence token; prompt tokens must not enter. Summing makes long responses' log-probabilities large in magnitude; DPO's implicit reward is a sum over tokens, which creates a length bias (longer chosen responses are easier to separate). Averaging per token (as SimPO does) removes the direct effect of the sum. It also changes the objective, and it does not make the model indifferent to length. Logs of tiny sequence probabilities are stable to compute as sums of log-softmax values; compute the margin in float32. Tokens shared by the chosen and rejected responses (for example a common prefix) contribute equally to both log-ratios and cancel in the margin, a useful unit test. Truncating one response of a pair but not the other, or applying different chat templates or end-token conventions to them, biases the margin.

**Reference log-probabilities** can be precomputed once per pair, since the reference is frozen, which halves the forward passes during training. This is invalid if the data, template, or truncation change, or if the reference must be quantized differently later. With LoRA, the reference is the base model with adapters disabled, so no second copy is needed.

**DPO does not guarantee that the chosen likelihood rises.** The loss depends only on the margin, so it can be minimized by pushing both log-probabilities down, the rejected faster. Empirically, chosen log-probabilities often decrease during DPO, probability mass moves to responses outside the dataset, and with similar chosen and rejected responses (many shared tokens) the gradient can lower the likelihood of good tokens. Adding an SFT term on chosen responses (as in RPO) counteracts this. A rejected answer may contain many good tokens; DPO penalizes the whole sequence, a credit-assignment limitation of sequence-level supervision with token-level parameter gradients.

**DPO is offline.** It optimizes on a fixed dataset of pairs, typically generated by other models or an earlier policy. It receives no on-policy correction: if the policy moves toward responses unlike any in the data, nothing evaluates them. Online or iterative DPO samples new responses from the current policy, labels them with a reward model or judge, and continues training, recovering much of the benefit of on-policy RL. The quality of pair construction (on-policy responses, informative contrasts, accurate labels) determines DPO's results more than its hyperparameters.

**Overfitting and validation.** With deterministic preferences, the loss can be driven to zero by making margins arbitrarily large, pushing the policy far from the reference regardless of $\beta$ (Azar et al., 2023). Track validation preference accuracy of the implicit reward, the average margin, the chosen and rejected log-probabilities, and generation quality; a decreasing loss with worsening generations is a known pattern. Examining the reference margin $\log\frac{\pi_{\text{ref}}(y_w)}{\pi_{\text{ref}}(y_l)}$ can reveal mislabelled or degenerate pairs. Label noise can be handled with conservative DPO (label smoothing in the logistic loss).

**A check before training.** Before the first update the policy and the reference are the same model, so every margin is zero and the loss is $\log2=0.693$ for any $\beta$. If the first logged loss is different, the two models are not seeing the same thing. Common causes are dropout left on in the policy, a different template or truncation for the precomputed reference, and a different numerical precision.

**Starting point.** DPO is usually applied to an SFT model, which also serves as the reference; starting from a base model gives a poor reference and poorly formatted outputs.

### Variants

The formulas for these variants, each with a small calculation, are in the section on mechanisms below. This is what distinguishes them.

**IPO** (Azar et al., 2023) replaces the logistic loss with a squared loss that targets a finite margin, $\big(\Delta/\beta-\frac{1}{2\tau}\big)^2$ in its notation, preventing margins from growing without bound on deterministic preferences.

**KTO** (Ethayarajh et al., 2024) uses unpaired binary feedback (each response labelled desirable or undesirable), inspired by prospect theory: it compares each response's implicit reward with a reference point estimated from the KL between policy and reference. Unpaired feedback (thumbs up or down) is far more abundant than paired comparisons.

**ORPO** (Hong et al., 2024) combines SFT with an odds-ratio penalty in one stage and needs no reference model. **SimPO** (Meng et al., 2024) uses the length-normalized average log-probability as the implicit reward with a target margin and no reference model, saving the reference forward pass. Reference-free methods trade the reference's regularization (useful with noisy preferences) for simplicity; in SimPO nothing anchors the absolute likelihoods, while in ORPO the SFT term does.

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

A PRM gives one score per step, and a rule is needed to turn the scores into one number for the solution. Suppose three steps are judged correct with probabilities 0.9, 0.9 and 0.5. The product is 0.405, the minimum is 0.5 and the mean is 0.767. The mean hides the weak step. The product punishes length: ten steps of 0.9 give 0.349, below the three-step solution that contains a doubtful step. The minimum looks only at the weakest step and ignores how many weak steps there are. Lightman et al. (2023) used the product, and the choice should be validated on held-out solutions.

### Selection at inference: best-of-$`n`$, self-consistency, and search

Given a model that sometimes solves a problem, sampling $n$ solutions and selecting one improves accuracy. **Best-of-$`n`$** with a verifier or reward model picks the highest-scoring sample; with a perfect verifier, accuracy becomes pass@$`n`$ (Chapter 11), the probability that at least one of $n$ samples is correct. With three independent samples that are each right with probability 0.3, pass@3 is $1-0.7^3=0.657$.

**Self-consistency** (majority voting; Wang et al., 2023) samples several reasoning chains and returns the most common final answer, with no verifier. It works because errors tend to scatter across different wrong answers while correct reasoning converges on the same answer; it fails when the model is systematically wrong or when answers are not easily compared. Suppose there are only two possible answers and three samples. If the right one has probability 0.6, it wins the vote with probability $0.6^3+3\times0.6^2\times0.4=0.648$. If it has probability 0.4, it wins with probability 0.352, so voting made things worse.

**Search** uses a PRM or value estimate to guide step-by-step expansion (beam search over steps, MCTS), spending compute where it is most useful.

### Rejection sampling and expert iteration

Sample $k$ solutions per training problem, keep those that pass the verifier, and fine-tune on them; repeat. This is rejection-sampling fine-tuning, or expert iteration (STaR; Zelikman et al., 2022): each round is policy improvement, with search (sampling plus filtering) as the improvement operator and SFT as the distillation step, resembling policy iteration.

**A round in numbers.** Take 100 problems: 50 are solved with probability 0.5 per sample, 30 with probability 0.1 and 20 never. A problem solved with probability $p$ needs $1/p$ samples on average before the first success, so 2 for the first kind and 10 for the second. With $k=4$ samples each, we expect a correct solution for $50(1-0.5^4)=46.9$ problems of the first kind, $30(1-0.9^4)=10.3$ of the second and none of the third. The kept solutions number about $50\times4\times0.5=100$ and $30\times4\times0.1=12$. The hard problems are 30% of the set and only 11% of the new training data, so the next model practises mostly what it already does well. Keeping at most one or two solutions per problem, and giving hard problems more samples, reduces this effect.

It needs a bootstrapping threshold: problems the model never solves provide no data, so the model must already solve some fraction; cold-start data (a small set of high-quality demonstrations of the desired reasoning format) or curricula from easy to hard problems get it started. The useful training regime is problems the model solves sometimes, neither always nor never. Self-training on its own outputs can collapse diversity, so mixing in fresh data and keeping several distinct solutions per problem helps. Policy-as-amortized-search has a ceiling: distillation can at best reproduce what search found.

### GRPO

Group relative policy optimization (Shao et al., 2024) is PPO without a learned critic. For each prompt $x$, sample a group of $G$ responses $y_1,\ldots,y_G$ from the current policy, score them with rewards $R_1,\ldots,R_G$, and give every token of response $i$ the same advantage, the reward standardized within the group:

```math
\hat A_i=\frac{R_i-\mathrm{mean}(R_{1:G})}{\mathrm{std}(R_{1:G})+\delta}.
```

The small constant $\delta$ only prevents a division by zero. For example, four responses have rewards 1, 0, 0 and 0. The mean is 0.25. The squared distances from it average $(0.5625+3\times0.0625)/4=0.1875$, so the standard deviation is 0.433. The advantages are $0.75/0.433=1.732$ for the correct response and $-0.25/0.433=-0.577$ for each wrong one. They add up to zero: the group only says which responses were better than the others.

Then maximize a PPO-style clipped objective with these advantages, usually with a KL penalty to a reference model added directly to the loss (with the $k_3$ estimator) rather than folded into the reward:

```math
\mathcal{J}(\theta)=\mathbb{E}\Big[\frac1G\sum_i\frac{1}{|y_i|}\sum_t\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1\pm\epsilon)\hat A_i\big)-\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\text{ref}})\Big],\qquad\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,< t})}{\pi_{\text{old}}(y_{i,t}\mid x,y_{i,< t})}.
```

Here $\epsilon$ is the clip range, for example 0.2, and $\rho_{i,t}$ compares the current policy with the one that wrote the response.

**One clipped token.** Suppose a token of the correct response has moved from probability 0.10 to 0.13, so $\rho=1.3$. With $\epsilon=0.2$ the two candidates are $1.3\times1.732=2.252$ and $1.2\times1.732=2.078$. The minimum is the second, which is a constant, so this token gives no more gradient. Now suppose a token of a wrong response has the same ratio. The candidates are $1.3\times(-0.577)=-0.751$ and $1.2\times(-0.577)=-0.693$. The minimum is the first, which still depends on the policy, so the gradient pushes the probability back down. Clipping stops a move that has already gone far in the direction the advantage wanted. It does not stop a correction.

**Why the group baseline works.** The mean reward of other samples for the same prompt is a Monte Carlo estimate of $V(x)$, the expected reward of the policy on that prompt. Subtracting it is the baseline of the policy-gradient theorem (Chapter 29): it removes prompt difficulty, which otherwise dominates reward variance (easy prompts give high rewards to every response). Same-prompt grouping is essential, since baselines from other prompts would not remove this. For iid groups of the same fixed size, including a response's own reward in the mean preserves the expected unnormalized gradient direction but changes its scale: the leave-one-out baseline $\frac{1}{G-1}\sum_{j\neq i}R_j$ (RLOO; Ahmadian et al., 2024), which is independent of sample $i$ and therefore exactly unbiased, gives advantages equal to $\frac{G}{G-1}$ times the mean-subtracted ones, so the two differ only by a constant scale. In the group above, the correct response has the leave-one-out advantage $1-0=1$ and each wrong one $0-\frac13=-\frac13$, which are $\frac43$ times $0.75$ and $-0.25$. Bias enters through the division by the group standard deviation, which depends on every sample. GRPO avoids a learned critic, not value information: it obtains the baseline by Monte Carlo instead, at the cost of $G$ samples per prompt, which play the role of a critic's estimate with variance shrinking as $1/G$.

**Binary rewards.** Suppose a group has $G$ samples and $k$ of them are correct. Write $\hat p=k/G$ for the observed success fraction. Using divisor $G$, the group variance is $\hat p(1-\hat p)$ because $R^2=R$ for a binary reward $R$. For a mixed group, divide the centered reward by the group’s standard deviation. Ignoring the small stabilizing epsilon gives $\sqrt{(1-\hat p)/\hat p}$ for a correct response and $-\sqrt{\hat p/(1-\hat p)}$ for an incorrect one. If all rewards match, the centered rewards and the reward-driven advantages are zero. Any explicit KL or entropy term can still have a gradient.

For the probability of getting a mixed group before sampling, use $p$ for the policy’s success probability on this prompt. If the $G$ samples are independent, the chance of all correct is $p^G$ and of all wrong is $(1-p)^G$. The remaining probability is $1-p^G-(1-p)^G$. For $p=0.2$ and $G=4$, this is $0.5888$. In a realized group with one success, $\hat p=1/4$ and the successful response’s standardized advantage is $\sqrt{3}$.

**Standard-deviation normalization** equalizes the scale of advantages across prompts, but it upweights prompts with low reward variance, those that are almost always or almost never solved, relative to their information content, and it amplifies noise when variance is tiny. Dr. GRPO (Liu et al., 2025) drops the standard-deviation division and the per-response length normalization, arguing both introduce biases; inclusive group-mean subtraction alone scales the expected unnormalized score gradient by $(G-1)/G$ for iid groups of fixed size $G>1$; a leave-one-out mean, or an explicit $G/(G-1)$ correction, preserves its expectation.

**Length normalization.** Dividing each response's token losses by its own length (sequence averaging) gives every response equal total weight, so tokens of long responses get less gradient each; for incorrect answers, this penalizes long wrong responses less per token, a pressure toward longer wrong answers. For two wrong responses of 100 and 1,000 tokens with the same advantage of $-0.577$, each token of the short one is pushed down with weight $0.00577$ and each token of the long one with weight $0.000577$, ten times less. Averaging over all tokens in the batch (token averaging) weights long responses more. Each choice introduces a bias; the important point is to choose deliberately and monitor response length.

**Every token shares the trajectory advantage.** GRPO assigns the same advantage to all tokens of a response, with no per-token credit assignment; with many samples, tokens that consistently appear in correct responses are reinforced on average. Process rewards can supply token- or step-level advantages, normalized per step rather than summed over arbitrary numbers of tokens, so that long chains are not automatically favoured.

**Only the policy's own tokens are trained.** When a response includes text that a tool returned, such as search results or program output, those tokens stay in the context and are masked out of the loss, as prompt tokens are. The policy did not choose them, so there is no action to reinforce. Without the mask, the update would teach the model to imitate tool output.

**GRPO does not make RL cheap.** Removing the critic saves memory and a forward-backward pass, but generation of $G$ long responses per prompt dominates cost; memory still scales with the number of generated continuations and their KV caches.

### What reasoning RL learns

**Length emergence.** DeepSeek-R1-Zero (DeepSeek-AI, 2025), trained with outcome-reward RL from a base model, spontaneously produced longer chains of thought with self-verification and backtracking as training progressed. Longer reasoning can help because a 10,000-token trajectory performs far more serial computation than a short answer: each generated token is another forward pass through the network conditioned on everything before it. But length can also become a reward hack (longer outputs explore more candidate answers or simply cost more), so the conditional value of length should be measured: accuracy as a function of length for fixed problems, not only average length.

**RL as distribution sharpening.** Much of the gain from RL on verifiable rewards can be explained as sharpening: shifting probability toward solutions the base model could already produce with lower probability, raising pass@1 toward the base model's pass@$`k`$. Some studies find that at large $k$, base models' pass@$`k`$ matches or exceeds RL-trained models', suggesting limited expansion of capability; others report new behaviours emerging with long training. Pure RL can discover behaviours absent from demonstrations, as R1-Zero did with self-reflection, but whether RL extends the support of solvable problems, rather than reweighting it, is an open empirical question.

**Distillation versus direct RL for small models.** Fine-tuning a small model on reasoning traces of a large RL-trained model often outperforms running RL on the small model directly, because the small model cannot discover the strategies itself within a reasonable budget; teacher reasoning quality matters.

**Pitfalls.** Data leakage is especially dangerous under RL: if test problems or their answers are in the training set, RL will find and exploit them. Rewards based only on final answers can encourage shortcuts (guessing answer formats, exploiting answer extraction). Catastrophic forgetting of non-reasoning skills requires mixing other data or rewards. Tool use during reasoning (code execution, search) improves credit assignment through precise feedback, but tool calls change the environment state, making replay and parallel rollouts harder.

### A complete recipe: from R1-Zero to R1

DeepSeek-R1 (DeepSeek-AI, 2025) is a useful example because the report describes the order of the stages. R1-Zero came first. It applied GRPO directly to a base model, with an accuracy reward and a format reward that asks for the reasoning inside marked tags. It learned to solve problems, and its reasoning was hard to read and mixed languages.

R1 added four stages. The first was a small SFT on thousands of long reasoning examples, the **cold start**, which gives RL a readable format to begin from. The second was RL on reasoning tasks, with an extra reward for keeping the reasoning in one language. The third used the resulting model to generate new data by rejection sampling. About 600,000 reasoning samples were joined to about 200,000 samples for writing, factual questions and similar tasks, and the base model was fine-tuned on them. The last was a second RL stage over all kinds of prompts, with verifiers where answers can be checked and reward models where they cannot.

Each stage repairs a problem left by the one before it: unreadable output, weak reasoning, lost general skills, and behaviour outside checkable tasks. The authors reported that they avoided a learned reward model in R1-Zero because it can be exploited during large-scale RL and adds cost. This is one successful recipe. It does not show that every stage is necessary for other models.

**Is the written reasoning the real reasoning?** A reward on the final answer does not require the text before it to describe how the answer was found. A correct answer with a convincing explanation is therefore not proof that the explanation was used. Chapter 160 explains how to test this by changing the reasoning and watching the answer.

### Test-time compute

Accuracy can be improved by spending more compute at inference: longer reasoning, more samples with voting or verification, or search. Snell et al. (2024) found that adaptive allocation, spending more on harder problems and less on easy ones, can substitute for large increases in model size on some tasks. Training-time and test-time compute are partially substitutable; the best split depends on how often the model will be used. Adaptive budgets use the model's confidence (agreement among samples, verifier scores) to stop early. Evaluations must report the sampling budget: comparing a model with 64 samples and majority voting against one with a single greedy sample is not a fair comparison.

## Evaluating post-training

### Quality versus divergence

Plot evaluation metrics against the KL divergence from the reference model during training, or against best-of-$`n`$'s $n$: true quality rises then falls once the policy overoptimizes the proxy reward (Chapter 35). The proxy reward is not an evaluation. Independent evaluation sources, such as a different reward model, human raters, verifiable benchmarks, and LLM judges validated against humans, must be used to choose checkpoints, and training should stop when independent evaluation peaks.

### Human and model judges

Human pairwise evaluation compares two systems' responses to the same prompts; aggregate win rates need confidence intervals by bootstrapping over prompts (Chapter 4), and ties must be handled consistently. LLM-as-judge evaluation (MT-Bench, AlpacaEval, Arena-Hard) scales cheaply but has known biases: position bias (test by swapping order and checking consistency), length bias (judges prefer longer answers; length-controlled win rates regress out length), self-preference (a judge favours outputs of its own model family), and susceptibility to confident or well-formatted wrong answers. For example, a judge prefers system A in 70% of the pairs when A is shown first and in 50% when A is shown second. Showing A first in every pair would report 70%. The average over both orders is 60%, and the position is worth 10 points in each direction. Reference-answer leakage, providing the judge with an answer that the evaluated model may have seen, distorts results. Judge ensembles and periodic human validation reduce these risks. Crowdsourced arenas aggregate many users' pairwise preferences into Bradley-Terry ratings; they reflect user preferences, including style preferences, rather than correctness.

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

The start of the chapter proved that the best policy is $`p^*(y)=q(y)e^{r(y)/\beta}/Z`$. A small case makes the cancellation of $Z$ visible. Three responses have reference probabilities $(0.5,0.3,0.2)$ and rewards $(0,1,2)$, with $\beta=1$. Multiplying each probability by $e^{r}$ gives $0.5$, $0.815$ and $1.478$. Their sum is $Z=2.793$, and dividing by it gives the best policy $(0.179,0.292,0.529)$.

Now compute $`r(y)-\beta\log[p^*(y)/q(y)]`$ for each response. All three give $1.027=\log Z$. The constant is unknown in a real problem, because computing it needs the reward of every possible response. It is the same for all responses to the prompt, so it disappears when two of them are compared. That is why DPO can be trained from pairs alone. The objective also behaves as derived: the reference itself scores $0.7$, the best policy scores $\log Z=1.027$, and the gap $0.327$ equals $`\mathrm{KL}(q\Vert p^*)`$.

The argument has limits. It relates a population model of preferences to a KL-regularized optimum. It does not prove that training on a finite set of pairs limits the KL of the whole policy. The support of the reference matters too: a response to which $q$ gives probability zero cannot receive probability while $\mathrm{KL}(p\Vert q)$ stays finite.

Finite deterministic pairs can keep improving their empirical logistic likelihood as margins grow. Contradictory comparisons, distribution shift, limited model capacity, and annotation noise further separate the fitted objective from the ideal population argument. Treat the reference as part of the derivation and monitor actual generation quality, rather than inferring a hard divergence bound from the presence of $\beta$ in a loss expression.

### A sequence preference is a direction in parameter space

For margin $\Delta=\beta[(\log p_w-\log q_w)-(\log p_l-\log q_l)]$, the gradient is $-\beta\sigma(-\Delta)(g_w-g_l)$, where $g_w=\nabla\log p_w$ and $g_l=\nabla\log p_l$. Along a small gradient-descent step, the preferred log-probability changes to first order by a quantity proportional to

```math
g_w^\top(g_w-g_l)=\Vert g_w\Vert ^2-g_w^\top g_l.
```

For example, let $g_w=(1,0)$ and $g_l=(2,1)$. The product is $1-2=-1$, so the preferred log-probability falls. For the rejected response the corresponding product is $g_l^\top(g_w-g_l)=2-5=-3$. It falls three times as fast, and the margin still grows.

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

This section derives the quantitative behaviour behind the methods above: where DPO and IPO put their population optimum, what the reference-free and unpaired objectives optimize, when majority voting converges to the wrong answer, how an imperfect verifier caps best-of-$`n`$, why process rewards should be potential differences, how group size trades informative prompts against informative samples, how many prompts a win-rate comparison needs, and how much KV-cache memory a rollout group occupies. The code at the end of the section reproduces the laboratory numbers, and the check in the graded practice reproduces the small worked examples.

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

The two losses can be compared on one pair that is always preferred in the same direction, with $\beta=1$ and $\tau=0.1$. The IPO target is $1/(2\tau)=5$. The slope of the DPO loss in $h$ is $-\sigma(-h)$. At $h=3$ it is $-0.047$, at $h=5$ it is $-0.0067$ and at $h=6$ it is $-0.0025$: always negative, so the margin keeps growing, more and more slowly. The slope of the IPO loss is $2(h-5)$. At the same points it is $-4$, $0$ and $+2$, so a margin that has gone too far is pulled back.

The implicit reward $\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$ inherits the identifiability of Bradley–Terry rewards (Chapter 35): two reward functions that differ by a function of the prompt alone induce the same optimal policy and the same preference probabilities, so DPO's reward is determined only up to a prompt-dependent shift. Rafailov et al. (2023) show that every equivalence class of rewards under such shifts is represented by the reparameterization, which is the sense in which DPO loses no generality relative to RLHF with a Bradley–Terry reward model.

### The reference-free and unpaired objectives in formulas

SimPO (Meng et al., 2024) uses the length-normalized log-likelihood as the reward and requires a margin $\gamma$:

```math
\mathcal{L}_{\text{SimPO}}=-\log\sigma\Big(\frac{\beta}{\vert y_w\vert}\log\pi_\theta(y_w\mid x)-\frac{\beta}{\vert y_l\vert}\log\pi_\theta(y_l\mid x)-\gamma\Big).
```

For example, the chosen response has two tokens with log-probabilities $-0.5$ and $-0.7$, and the rejected one has four tokens that average $-0.9$. The averages are $-0.6$ and $-0.9$. With $\beta=2$ and $\gamma=0.5$ the argument of the sigmoid is $2\times0.3-0.5=0.1$, and the loss is $0.644$. The sums would have been $-1.2$ and $-3.6$. Most of that gap comes from the two extra tokens, not from how likely each token is.

Dividing by length removes the direct sum-over-tokens factor, but does not eliminate length preferences or make the score the sequence sampling probability. Ordinary autoregressive generation uses a product of conditional token probabilities; its length-normalized geometric mean is a different ranking criterion. Without a reference, nothing ties the absolute likelihood of the chosen response to its starting value.

ORPO (Hong et al., 2024) adds an odds-ratio term to the SFT loss. With the length-normalized likelihood $P_\theta(y\mid x)=\exp\big(\frac{1}{\vert y\vert}\sum_t\log\pi_\theta(y_t\mid x,y_{< t})\big)$ and odds $P/(1-P)$,

```math
\mathcal{L}_{\text{ORPO}}=\mathcal{L}_{\text{SFT}}(y_w)-\lambda\log\sigma\Big(\log\frac{\mathrm{odds}_\theta(y_w\mid x)}{\mathrm{odds}_\theta(y_l\mid x)}\Big).
```

If $P_\theta$ is 0.6 for the chosen response and 0.5 for the rejected one, the odds are $0.6/0.4=1.5$ and $0.5/0.5=1$. The logarithm of their ratio is $\log1.5$, and the second term is $-\lambda\log0.6=0.511\lambda$. The SFT loss per token is also $-\log0.6=0.511$, so with $\lambda=0.1$ the total is $0.562$.

The SFT term is the anchor that the reference provides in DPO; ORPO is therefore not "DPO without a reference" but a single-stage replacement for SFT followed by preference optimization.

KTO (Ethayarajh et al., 2024) needs only a label saying whether a single response is desirable. It starts from the same quantity as DPO, the log-ratio $r_\theta=\log[\pi_\theta(y\mid x)/\pi_{\text{ref}}(y\mid x)]$. It then asks whether $r_\theta$ is above or below a reference point $z_0$, and turns the answer into a value between 0 and 1:

```math
v(y)=\begin{cases}\sigma\big(\beta(r_\theta-z_0)\big) & \text{if } y \text{ is desirable},\\ \sigma\big(\beta(z_0-r_\theta)\big) & \text{if } y \text{ is undesirable.}\end{cases}
```

The loss for one response is $\lambda(1-v)$, with one weight $\lambda$ for desirable responses and another for undesirable ones, so that the rarer kind is not drowned out. Take $\beta=1$, $z_0=0$, $\lambda=1$ and a response whose probability is 1.5 times its reference probability, so $r_\theta=\log1.5$. If it is labelled desirable, the value is $0.6$ and the loss is $0.4$. If it is labelled undesirable, the value is $0.4$ and the loss is $0.6$.

The reference point is meant to be the typical log-ratio, that is, the KL between the policy and the reference. In practice it is estimated from responses in the batch paired with the wrong prompts, set to zero if the estimate is negative, and treated as a constant when gradients are computed. It is a practical substitute and not an unbiased estimate of that KL.

The sigmoid is flat at both ends. An example that is already handled well gives little gradient, as in DPO. An example that is very badly handled also gives little gradient, unlike in DPO. This limits the damage from a wrong label, and it also slows learning on hard but correct examples.

### Self-consistency converges to the plurality answer

Majority voting over $k$ samples returns the most frequent final answer. By the law of large numbers, the answer frequencies converge to their probabilities, so as $k\to\infty$ majority voting returns the answer with the highest probability under the model, the mode of the answer distribution, which is the correct answer only if the correct answer is more likely than every individual wrong answer. The condition is a plurality condition, weaker than $p>1/2$ but not implied by a high single-sample accuracy. In the laboratory, with correct-answer probability 0.4 and the remaining mass spread over six wrong answers of 0.1 each, accuracy rises from 0.40 with one sample to 0.60 with 5, 0.95 with 25, and 1.00 with 101. With the same 0.4 but a single wrong answer of probability 0.5, accuracy falls with more samples: 0.40, 0.39, 0.30, and 0.14. Majority voting amplifies whatever the model's most likely answer is, which is why it helps on problems where errors scatter (arithmetic slips) and hurts on problems with a common misconception.

### Best-of-$`n`$ with an imperfect verifier

Let a sample be correct with probability $p$, and let the verifier accept correct samples with probability $a$ and wrong ones with probability $b$. Returning a uniformly random accepted sample, or a random sample when none is accepted, gives, with $q=pa+(1-p)b$ the acceptance probability of one sample,

```math
\mathrm{acc}(n)=\big(1-(1-q)^n\big)\frac{pa}{q}+(1-q)^n\frac{p(1-a)}{1-q},
```

because an accepted sample is correct with probability $pa/q$ and a rejected one with probability $p(1-a)/(1-q)$. As $n$ grows, accuracy approaches the precision of the verifier, $pa/(pa+(1-p)b)$, not 1. With $p=0.3$, $a=0.9$, and $b=0.2$, accuracy is 0.30 at $n=1$, 0.585 at $n=4$, and 0.659 at $n=16$ and beyond, matching simulation to within 0.005. The limit can be seen by counting. Out of 100 samples, 30 are correct and the verifier accepts 27 of them. The other 70 are wrong and it accepts 14. An accepted sample is therefore correct with probability $27/41=0.659$, however many samples were drawn to find it. Two practical conclusions follow. Increasing $n$ beyond the point where some sample is almost always accepted buys nothing; only a better verifier does. And reporting pass@$`n`$, which assumes a perfect verifier, overstates what a system with a learned reward model or LLM judge will achieve with the same samples.

### Process rewards: Monte Carlo labels and potential-based shaping

Monte Carlo step labels estimate the probability $q$ that a reasoning prefix leads to a correct answer by completing it $m$ times. The estimate is binomial, with standard error $\sqrt{q(1-q)/m}$: for $q=0.3$, 0.162 with $m=8$ and 0.057 with $m=64$ (simulation agrees). With $m=8$, a prefix that succeeds 30% of the time is labelled as a certain failure 5.8% of the time, so hard but correct steps are systematically mislabelled at small budgets; the labelling cost is $m$ completions per step per solution.

How the step scores enter the reward also matters. If a PRM gives every correct-looking step a positive reward and these are summed, the return grows with the number of steps, and the policy learns to write more steps: a chain of 20 steps at 0.1 per step collects 2.0, a chain of 5 collects 0.5, for the same final answer. Potential-based shaping (Ng, Harada, and Russell, 1999) avoids this. With a potential $\Phi$ over states, here the PRM's estimated probability of success after each prefix, the shaping reward $F(s,s')=\gamma\Phi(s')-\Phi(s)$ telescopes along any trajectory: for $\gamma=1$, $\sum_tF(s_t,s_{t+1})=\Phi(s_T)-\Phi(s_0)$, which depends only on the endpoints. For example, let the estimated probabilities of success be 0.2 before the first step and 0.5, 0.4 and 0.9 after each of three steps. The shaping rewards are $+0.3$, $-0.1$ and $+0.5$. The weak second step is penalized, and the total is $0.7=0.9-0.2$. A longer path from 0.2 to 0.9 would collect the same total. Both chains then receive $0.8$ in the laboratory because they have the same endpoints. Policy invariance requires an additional boundary condition: in an episodic task set the terminal potential to zero (or a common constant for a fixed undiscounted horizon), or retain the continuing-task limit with bounded potential and discount below one. A response-dependent terminal potential changes the terminal objective. In general the discounted shaping return is $-\Phi(s_0)+\gamma^T\Phi(s_T)$, so prefix-value differences alone do not guarantee invariance. The check below includes a terminal-potential counterexample and its zero-terminal repair. [Ng, Harada, and Russell (1999)](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) give the policy-invariance theorem; a PRM can also deliberately define a new objective instead of serving as invariant shaping.

### Choosing the group size

With binary rewards and success probability $p$ on a prompt, a group of $G$ samples carries gradient only if it is mixed, which happens with probability $1-p^G-(1-p)^G$. For a fixed budget of samples, group size trades two quantities. The fraction of samples in informative groups rises with $G$: for a hard prompt with $p=0.05$ it is 0.19 at $G=4$, 0.56 at $G=16$, and 0.96 at $G=64$. The number of distinct informative prompts per 1,024 samples falls: 47.5 at $G=4$, 35.8 at $G=16$, and 15.4 at $G=64$ (the same values hold for $p=0.95$ by symmetry, and at $p=0.5$ the counts are 224, 64, and 16). Large groups are needed to obtain any signal from prompts near the edges of the model's ability and give a lower-variance baseline; small groups spread the budget over more prompts, which reduces the variance contributed by prompt sampling. Filtering prompts toward intermediate success rates relaxes the trade-off, which is the motivation for dynamic sampling.

### Win rates: sample size and length control

A pairwise win rate near 50% estimated from $n$ independent prompts has standard error about $0.5/\sqrt n$, so a 95% interval of half-width 0.02 needs $n=(1.96\times0.5/0.02)^2\approx2{,}401$ prompts. Comparisons on a few hundred prompts can therefore resolve differences of about 5 to 7 points, not 1 or 2. For instance, 120 wins out of 200 prompts is a win rate of 0.60 with standard error $\sqrt{0.6\times0.4/200}=0.035$, and the 95% interval runs from 0.532 to 0.668. The system is probably better, and the size of the advantage is still very uncertain. Ties, multiple samples per prompt, and multiple judges per response make the observations dependent, and the interval should be computed by bootstrapping over prompts (Chapter 4).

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

so a token gains probability only if $p_k>\sum_jp_j^2-p_l$, that is, only if it is more likely than the distribution's collision probability (minus the small $p_l$). The mass removed from $l$, and more, flows to the few most likely tokens; most other tokens *lose* mass. Ren and Sutherland (2024) call this the squeezing effect and show that it is strongest when the pushed-down token is already unlikely, which is the typical situation for an off-policy rejected response: the negative gradient sharpens the distribution toward its mode.

Four tokens show the effect. Their probabilities are $(0.6,0.3,0.08,0.02)$, and the last is pushed down. The collision probability is $0.36+0.09+0.0064+0.0004=0.4568$, and the threshold is $0.4568-0.02=0.4368$. Only the first token is above it. For a small step $\eta$ the log-probabilities of the first three change by $+0.163\eta$, $-0.137\eta$ and $-0.357\eta$. Nobody asked for the second and third tokens to become less likely. They lose because the most likely token takes the freed mass, and more.

In the laboratory, five gradient steps that push down a token of probability 0.0054 in a 20-token softmax raise the top token from 0.193 to 0.324, and 17 of the 19 other tokens lose probability (the first-order rule predicts 16 at the first step; the threshold rises as the top token grows).

**Likelihood displacement.** Razin et al. (2024) analyse the full DPO gradient in an unconstrained-features model, in which the hidden representations are treated as free parameters. For single-token responses with output embeddings $W_y$ and a trainable hidden vector $h$, the DPO margin depends on $h$ only through $(W_{y^+}-W_{y^-})^\top h$ (the log-partition function cancels), so every step moves $h$ along $W_{y^+}-W_{y^-}$, and

```math
\Delta\log\pi(y^+)\propto\big\langle W_{y^+}-\mathbb E_{\pi}[W_y],\ W_{y^+}-W_{y^-}\big\rangle.
```

The preferred response gains likelihood only if its embedding, centred by the model's mean embedding, has a positive projection on the difference between preferred and rejected embeddings.

A case in two dimensions can be done by hand. The chosen token has embedding $(1,0)$, the rejected one $(0.8,-0.6)$ and a third token $(0,3)$. All three start with probability $\frac13$, so the mean embedding is $(0.6,0.8)$. The update direction is the chosen minus the rejected embedding, $(0.2,0.6)$. The centred chosen embedding is $(0.4,-0.8)$, and its product with the direction is $0.08-0.48=-0.4$: the chosen token loses. The rejected token has product $-0.8$ and loses more, so the margin improves. The third token has product $+1.2$ and takes the mass. It never appeared in the pair.

When the two embeddings are similar, the difference is small and dominated by directions that may favour other tokens, and the preferred likelihood falls while the margin still grows. For multi-token responses the authors define the **centred hidden embedding similarity** $`\mathrm{CHES}(y^+,y^-)=\langle\sum_kh^+_k,\sum_kh^-_k\rangle-\Vert\sum_kh^+_k\Vert^2`$, built from the hidden states that precede each token, and show that pairs with high CHES drive displacement. Filtering such pairs mitigated a striking failure in their experiments: training on refusal-versus-refusal pairs reduced Llama-3-8B-Instruct's refusal rate on harmful prompts from 74.4 to 33.4 percent, because mass displaced from the preferred refusal moved to harmful responses. The laboratory runs 30 DPO steps on 400 single-token pairs in this model: the single-token score $\langle W_{y^+}-\mathbb E W,\ W_{y^-}-W_{y^+}\rangle$ correlates at $-0.887$ with the change in the preferred log-probability, which fell in none of the lowest-quartile pairs and in all of the highest-quartile pairs. Remedies follow from the mechanism: curate pairs whose responses differ substantially, add a likelihood term on preferred responses (DPO-Positive, RPO), or sample pairs on-policy, where the rejected response is not already improbable.

## Online and offline preference optimisation: the coverage argument

Suppose the reference gives three responses probabilities 0.50, 0.49 and 0.01, and the third is the best. A pair drawn from the reference contains the third response with probability $1-0.99^2=0.0199$, about 2 pairs in every 100. The offline data say a great deal about the first two and almost nothing about the best one. If a policy learns to give it probability 0.3, pairs drawn from that policy contain it with probability $1-0.7^2=0.51$.

DPO's derivation equates a population optimum with the RLHF optimum, but a finite offline dataset only constrains the policy where it has comparisons. With a policy class that generalises across responses (shared features), the fitted policy extrapolates into regions with no data, and whether that extrapolation is good depends on the inductive bias, not on preferences. On-policy methods sample comparisons where the current policy puts its mass, so each round corrects the region the policy actually occupies. The empirical picture is consistent with this but more nuanced: Tang et al. (2024) found a clear advantage of online over offline methods, yet in their ablations offline coverage and data quality alone did not explain it, and offline-trained policies were better pairwise classifiers but worse generators than online-trained ones; Tajwar et al. (2024) found that methods using on-policy sampling or a "negative gradient" on poor responses outperformed offline and maximum-likelihood objectives. Xu et al. (2024) reached the related conclusion that a carefully tuned PPO outperformed DPO across their benchmarks, attributing part of DPO's weakness to distribution shift between the policy and the preference data.

Theory makes the same point through **coverage**. Offline guarantees for KL-regularised preference optimisation require that the data cover the responses the optimal policy uses; when they do not, the learned implicit reward is unconstrained there. χPO (Huang et al., 2024) replaces the logarithmic link in DPO's implicit reward by one that adds a $\chi^2$-divergence penalty, which penalises leaving the data support more strongly than KL, and proves guarantees under single-policy coverage that DPO lacks. XPO (Xie et al., 2024) adds an exploration bonus to online DPO so that the sampling policy deliberately visits under-covered responses, with sample-efficiency guarantees.

The laboratory makes coverage concrete. Responses lie on a line $x\in[-3,3]$, the true reward rises to its maximum of 1 at $x=1$ and then falls, and the reference concentrates on $x<0$, with only 0.027 of its mass above zero. A policy that adds a quadratic function of $x$ to the reference logits is trained with DPO ($\beta=0.1$) on 400 pairs. Offline, with pairs from the reference, it reaches a true reward of $-0.109$ (mean position $-0.11$): the data say "larger $x$ is better" only where $x<0$, and the fitted curvature keeps the policy near the data. Online, with the same 400 pairs sampled in eight rounds from the current policy, it reaches $+0.519$ with mean position $+0.57$, close to the peak, because later rounds compare responses in the region the policy has moved to.

## Intransitive preferences and Nash learning

Bradley–Terry assumes a scalar utility, so its preferences are transitive. Aggregated human preferences need not be: if three annotator groups each rank three responses differently, the majority can prefer $a$ to $b$, $b$ to $c$ and $c$ to $a$.

Let the three groups have equal size and the orders $a>b>c$, $b>c>a$ and $c>a>b$. Two groups out of three prefer $a$ to $b$, two prefer $b$ to $c$ and two prefer $c$ to $a$. No scores can satisfy $r_a>r_b>r_c>r_a$. A policy that always answers $a$ is preferred to one that always answers $c$ only $\frac13$ of the time. A policy that picks each response with probability $\frac13$ scores $\frac13\left(\frac12+\frac23+\frac13\right)=\frac12$ against any single response, so nobody can exploit it.

Fitting a scalar reward to cyclic preferences averages the cycle away, and the greedy policy picks one member of the cycle, which loses to another member most of the time.

Nash learning from human feedback (Munos et al., 2024) drops the scalar reward and works with the preference model $\mathcal P(y\succ y')$ directly. Define the preference of policy $\pi$ over $\pi'$ as $\mathcal P(\pi\succ\pi')=\mathbb E_{y\sim\pi,y'\sim\pi'}\mathcal P(y\succ y')$. The game is symmetric and constant-sum ($\mathcal P(\pi\succ\pi')+\mathcal P(\pi'\succ\pi)=1$), so it has a Nash equilibrium $\pi^\star$, and by the minimax theorem $\pi^\star$ is preferred to *every* policy with probability at least one half. When preferences are transitive and Bradley–Terry holds, the equilibrium concentrates on the highest-reward response, recovering RLHF's answer; when they are cyclic, it mixes over the cycle. Self-play algorithms (mirror descent on the game, and SPIN's related iterative scheme) approximate it, with KL regularisation toward a reference as in RLHF.

The laboratory has three responses in a 0.8-probability cycle and a fourth that loses to all of them with probability 0.9. The Bradley–Terry fit gives the cyclic three the same reward (0.549 each) and the fourth $-1.648$; the greedy policy picks one cyclic response, whose worst-case win rate against a best-responding opponent is 0.20. Hedge self-play converges to the uniform mixture over the cycle (0.333 each), whose worst-case win rate is 0.500.

## The 2025 revisions of GRPO

The GRPO objective written earlier in this chapter was revised several times in 2025. Chapter 152 derives the sequence-level ratio of GSPO, the rollout–training mismatch with its truncated importance-sampling correction, and the entropy dynamics of policy-gradient training, and reproduces the sharpening experiment; this section adds the revisions that concern the clipped objective itself.

**Clip-higher (DAPO).** For a positive-advantage sample, its own PPO objective becomes flat when its ratio exceeds $1+\epsilon$. That point corresponds to an absolute increase of $\epsilon p_{\mathrm{old}}$, smaller for rare tokens. Other samples can still push its probability higher. Suppose the old probability of action A was 0.1 and the new one is 0.13. Its positive term is flat with upper ratio 1.2. The other action has moved from 0.9 to 0.87, a ratio of about 0.967. With a negative advantage it still supplies a gradient that lowers its own probability and therefore raises A's. Clipping changes the incentive from each sample. It does not impose a probability limit on the updated policy. DAPO (Yu et al., 2025) decouples the bounds and raises the upper one ($\epsilon_{\mathrm{low}}=0.2$, $\epsilon_{\mathrm{high}}=0.28$ in the paper), which leaves the protection against collapsing probabilities unchanged and lets rare tokens grow faster. In the laboratory, one round of updates raises a rewarded token from 0.02 to 0.0243 with $\epsilon_{\mathrm{high}}=0.2$ and to 0.0258 with 0.28, against 0.9979 without clipping; a token starting at 0.5 reaches 0.6006 and 0.6419. DAPO's other changes are dynamic sampling (resample prompts whose groups are all correct or all wrong, which carry no gradient, as derived earlier), token-level averaging of the loss over all tokens in the batch (so long responses are not down-weighted per token), and a soft penalty for responses that approach the length limit.

**Dr. GRPO.** Liu et al. (2025) remove the per-response division by length and the division by the group standard deviation, whose biases this chapter derived (the length term favours long wrong answers; the standard deviation reweights prompts by their difficulty); they report similar accuracy with shorter incorrect responses.

**CISPO.** MiniMax-M1 (2025) observed that clipping removes the gradient of exactly the tokens whose probability changed most, which in long reasoning traces are often rare "fork" tokens (such as "wait" or "however") that start a reflection. CISPO clips the importance weight but keeps every token's gradient: the loss is $-\mathrm{sg}(\hat r_{i,t})\thinspace\hat A_i\log\pi_\theta(o_{i,t}\mid\cdot)$, with $\hat r$ the ratio clipped to a range and $\mathrm{sg}$ a stop-gradient, so the weight is bounded but no token is dropped. For a token with advantage $+1$, ratio 1.5 and upper bound 1.2, the clipped PPO term is the constant 1.2 and its gradient is zero. CISPO gives $1.2\nabla\log\pi$. Without any clipping the gradient would be $1.5\nabla\log\pi$. The paper reports a twofold speed-up over DAPO in a controlled comparison on Qwen2.5-32B. Clipping the weight introduces bias, traded for variance control, the same trade as truncated importance sampling in Chapter 152.

**What the revisions do and do not show.** Each revision fixes a derivable bias or variance problem. The evidence for each comes mostly from mathematical-reasoning benchmarks with a few base models, and the effects interact; ScaleRL (Khatri et al., 2025) addressed this by fitting a saturating curve of validation pass rate against RL compute, $R_C-R_0=(A-R_0)/(1+(C_{\mathrm{mid}}/C)^B)$, to many ablations totalling over 400,000 GPU-hours, and found that choices such as loss aggregation, normalisation and the off-policy algorithm mainly changed the efficiency ($B$, $C_{\mathrm{mid}}$) rather than the asymptote $A$, while some recipes did change the asymptote. Two 2025 findings complicate the interpretation of reasoning RL further. Shao et al. (2025) found that RL with *spurious* rewards (random or even incorrect) improved Qwen2.5-Math-7B by 21.4 points on MATH-500, against 29.1 points with true rewards, but often failed on other model families; they traced the effect to GRPO's clipping bias, which amplified a behaviour the base model already preferred (reasoning in code, whose frequency rose from 65 to over 90 percent). Wang et al. (2025) found that RL on a single training example raised Qwen2.5-Math-1.5B from 36.0 to 73.6 percent on MATH500, matching training on a 1,200-example subset, with similar effects on other models and with both GRPO and PPO. Both results argue for testing claims on several base model families and against attributing every RL gain to the information in the reward.

## Process rewards revisited: progress and implicit rewards

**Progress as advantage.** A process reward model trained to predict the probability of eventual success from a prefix is a value function $V$ for some completion policy. Setlur et al. (2024) argue that the right step-level reward is not the value of the new prefix but the *progress* it makes: the advantage $A^\mu(s,a)=Q^\mu(s,a)-V^\mu(s)$ of the step under a **prover** policy $\mu$, the change in the prover's probability of success. A step can have a high value merely because the problem is easy, while progress measures what the step contributed. This is potential-based shaping with $\Phi=V^\mu$ (the shaping section above). Over a finished solution the progress adds up to the final outcome minus $V^\mu$ at the prompt. The second term is the same for every response, so the best policy is still the one that succeeds most often. The analysis shows that provers somewhat different from the base policy, neither much stronger nor much weaker, give the most useful signal. They report that search guided by such process advantage verifiers was more accurate and compute-efficient than search guided by outcome reward models, and that online RL with them was several times more sample-efficient.

**Implicit process rewards.** Rafailov et al. (2024) observe that the DPO parameterisation of the reward, $r(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$, decomposes over tokens, and that in the token-level MDP the partial sums $\beta\sum_{k\le t}\log\frac{\pi_\theta(y_k\mid\cdot)}{\pi_{\mathrm{ref}}(y_k\mid\cdot)}$ behave as Q-function estimates up to a prompt-dependent constant. A model trained only on sequence-level outcome labels in this parameterisation therefore yields dense per-token rewards for free. PRIME (Cui et al., 2025) uses this: it trains an implicit process reward model online on outcome labels and feeds its token-level rewards, together with the outcome reward, into RL, avoiding separate step-level annotation.

## Scaling laws for test-time compute

**The repeated-sampling law, derived.** Brown et al. (2024) observed that coverage, the fraction of problems solved by at least one of $k$ samples, grows smoothly over four orders of magnitude of $k$ and fitted it with an exponentiated power law. A simple model explains power-law behaviour. Let each problem have a per-sample success probability $p$ drawn from a distribution over problems, with independent samples. Coverage is $c(k)=1-\mathbb E[(1-p)^k]$. If the density of $p$ near zero behaves like $p^{a-1}$, the failure probability $\mathbb E[(1-p)^k]$ is dominated by hard problems, and for a $\mathrm{Beta}(a,b)$ distribution it is exactly

```math
1-c(k)=\frac{B(a,b+k)}{B(a,b)}=\frac{\Gamma(a+b)\thinspace\Gamma(b+k)}{\Gamma(b)\thinspace\Gamma(a+b+k)}\sim\frac{\Gamma(a+b)}{\Gamma(b)}\thinspace k^{-a},
```

a power law in $k$ whose exponent is the shape of the difficulty distribution near zero. The simplest case is $a=b=1$, where every success probability between 0 and 1 is equally common. The formula becomes $1/(k+1)$: half of the attempts fail with one sample, 10% of the problems are still unsolved after 9 samples and 1% after 99. Each further factor of ten in samples removes nine tenths of the remaining failures. With $a=0.4$ there are many more very hard problems, and a factor of ten removes only about 60% of them. Problems with $p=0$ exactly (unsolvable by this model) add a floor that no amount of sampling removes, which bends the curve. In the laboratory, 2,000 problems with $\mathrm{Beta}(0.4,2)$ difficulties and 1,024 samples each give a log–log slope of the failure rate of $-0.368$ between $k=4$ and 64 (the asymptotic theory says $-0.4$); extrapolating that fit to $k=1{,}024$ predicts a pass rate of 0.918, against 0.917 measured with the unbiased estimator and 0.922 from the Beta formula. Coverage is not accuracy: without a perfect verifier, selection from the samples plateaus (the imperfect-verifier section above), which Brown et al. also observed for majority voting and reward models beyond about a hundred samples.

**Compute-optimal allocation.** Snell et al. (2024) showed that allocating test-time compute adaptively by estimated difficulty can match a model several times larger on some problems, and that the best strategy (parallel sampling against sequential revision, or search against a verifier) depends on difficulty. The simplest version is allocation of a sample budget across problems. With known success probabilities, the marginal gain of one more sample on problem $i$ after $n$ samples is $p_i(1-p_i)^n$, a decreasing function of $n$, so a greedy allocation is optimal for this separable concave objective. Take two problems with success probabilities 0.5 and 0.1 and a budget of four samples. The gains of successive samples are $0.5,0.25,0.125,\ldots$ on the first and $0.1,0.09,\ldots$ on the second. The four largest are three from the first and one from the second, which solve $0.875+0.1=0.975$ problems on average. Two samples each would solve $0.75+0.19=0.94$. In the laboratory, with $\mathrm{Beta}(0.4,2)$ difficulties and an average of eight samples per problem, uniform allocation solves 0.497 of the problems and the greedy allocation 0.561, while giving 293 of the 1,000 problems no samples at all, those whose success probability is too low to repay the budget. Real systems do not know $p_i$ and must estimate it from a few samples or from a difficulty predictor, which is where most of the practical difficulty lies.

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

**Q4 (math). "GRPO normalizes advantages by the group's standard deviation and averages the loss over tokens per sequence. What biases does that introduce?"** For a prompt with $G$ sampled responses and rewards $r_i$, GRPO uses $A_i=(r_i-\bar r)/\mathrm{std}(r)$. Dividing by the standard deviation upweights prompts whose rewards vary little: with binary correctness and success rate $p$, the standard deviation is $\sqrt{p(1-p)}$, so a prompt with $p=0.05$ or $p=0.95$ has its advantages magnified by about $2.3$ times relative to $p=0.5$, emphasizing very easy and very hard prompts. This is the limit of large groups, in which the group standard deviation is close to the true one. Exercise 36.22 shows that the effect is much weaker in small groups. Averaging each sequence's token losses over its own length gives each token in a short response more weight than each token in a long one, so for incorrect answers (negative advantage) long responses are penalized less per token, which can encourage longer wrong answers. Liu et al. (2025, "Dr. GRPO") identified both effects and proposed removing the standard-deviation normalization and normalizing by a constant instead of per-sequence length. Other refinements (DAPO) raise the upper clip bound to prevent entropy collapse, filter groups whose rewards are all equal (which give zero advantage, as the short questions above discuss), and use token-level loss averaging across the batch.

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

**Q10 (math). "Q3 said that a falling chosen log-probability need not be a bug. Which mechanisms cause it, and can you predict which pairs will show it?"** The loss depends only on the margin. Two mechanisms explain the fall. The negative gradient on an already unlikely rejected response raises every other logit in proportion to its probability, so only tokens more likely than the collision probability $\sum_jp_j^2$ gain mass (squeezing); in the laboratory 17 of 19 other tokens lose mass while the top token rises from 0.193 to 0.324. And when chosen and rejected responses have similar representations, the update direction $W_{y^+}-W_{y^-}$ is nearly orthogonal to, or opposed to, the chosen response's centred embedding, so its likelihood falls (likelihood displacement; the laboratory's similarity score correlates at $-0.887$ with the change). Check generations and the mass on responses outside the data; filter high-CHES pairs, add a likelihood term on chosen responses, or sample pairs on-policy.

**Q11 (depth). "Why do online preference methods beat offline DPO, and what does theory say?"** Offline data constrain the policy only where they have comparisons; a generalising policy extrapolates elsewhere according to its inductive bias. Online sampling places comparisons where the current policy is, so errors there are corrected round by round. In the laboratory, with a reference that covers only half the response space, offline DPO reaches a true reward of $-0.109$ and online DPO, with the same number of pairs, $+0.519$. Theory requires coverage of the optimal policy for offline guarantees; χPO strengthens the regulariser to $\chi^2$ and obtains guarantees under weaker coverage, and XPO adds an exploration bonus to online DPO. Empirically the gap is real but its cause is debated: Tang et al. found coverage alone did not explain it in their ablations.

**Q12 (depth). "Human preferences in our data are intransitive. What breaks, and what would you use instead of a reward model?"** A Bradley–Terry reward cannot represent a cycle: it assigns the cycle equal rewards and the greedy policy picks one member, which a best-responding opponent beats (worst-case win rate 0.20 in the laboratory). Treat the preference model as a two-player symmetric game and seek its Nash equilibrium, which is preferred to every policy with probability at least one half; in the laboratory, self-play converges to the uniform mixture over the cycle, with worst-case win rate 0.500. Nash learning from human feedback implements this with mirror-descent self-play and a KL anchor.

**Q13 (depth). "What is clip-higher, and why does it help reasoning RL?"** With a positive advantage, PPO clipping stops a token's own gradient once its ratio exceeds $1+\epsilon$. Its own reward can therefore raise it only to about $(1+\epsilon)p_{\mathrm{old}}$ in one round, which is almost nothing for a rare exploratory token, although other samples can still move it. Likely tokens can grow much more in absolute terms, which is one route to a collapse of entropy. Raising only the upper bound (DAPO: 0.28 instead of 0.2) lets rare tokens grow faster without loosening the lower bound; in the laboratory a token at 0.02 reaches 0.0243 or 0.0258 in one round. CISPO goes further by clipping the importance weight but keeping every token's gradient, which matters for rare "fork" tokens in long reasoning.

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

*Solution.* Counting only this token's own clipped term, to about $(1+\epsilon)p$, an absolute gain of $\epsilon p$: 0.004 for $p=0.02$ and 0.1 for $p=0.5$ at $\epsilon=0.2$. A rare token's absolute growth is 25 times smaller, which is the asymmetry clip-higher addresses (the laboratory's values include one step of overshoot).

## Graded practice: preference optimization to reasoning RL

The first five exercises need only the definitions and a calculator. The others are at interview level. Their themes, such as writing the DPO loss, comparing GRPO with PPO, debugging a GRPO loop and catching a model that games its verifier, appear in published collections of interview questions. The collections we read do not tie any of these questions to a named company, so none is presented that way here. Try each exercise before reading its solution.

### Warm-up

**Exercise 36.9.** For the chosen response, the policy's log-probability is $-12$ and the reference's is $-14$. For the rejected response they are $-15$ and $-14$. With $\beta=0.1$, compute the margin, the DPO loss and the gradient weight.

*Solution.* The log-ratios are $+2$ and $-1$, so the margin is $0.1\times3=0.3$. The loss is $-\log\sigma(0.3)=0.554$ and the weight is $\sigma(-0.3)=0.426$. The policy has moved the pair by a factor of $e^3\approx20$ relative to the reference, yet the loss is still close to the initial $0.693$. A small $\beta$ makes the loss ask for large changes.

**Exercise 36.10.** Four responses have rewards $(1,0.5,0,0.5)$. Compute the GRPO advantages and the leave-one-out advantages. What happens to each if every reward is doubled and then raised by 3?

*Solution.* The mean is 0.5 and the variance is $(0.25+0+0.25+0)/4=0.125$, so the standard deviation is 0.354. The GRPO advantages are $(1.414,0,-1.414,0)$. The leave-one-out baselines are $\frac13$, $\frac12$, $\frac23$ and $\frac12$, and the advantages are $(\frac23,0,-\frac23,0)$. Adding 3 changes nothing in either case. Doubling leaves the GRPO advantages as they are and doubles the leave-one-out ones.

**Exercise 36.11.** With $\epsilon=0.2$, find the clipped objective for the four combinations of advantage $+1$ or $-1$ and ratio 1.3 or 0.7. Which ones have no gradient?

*Solution.* For advantage $+1$ the values are $\min(1.3,1.2)=1.2$ and $\min(0.7,0.8)=0.7$. For advantage $-1$ they are $\min(-1.3,-1.2)=-1.3$ and $\min(-0.7,-0.8)=-0.8$. The first and the last are constants, so they have no gradient. In both, the policy has already moved more than 20% in the direction the advantage asked for. In the other two it has moved the wrong way, and the gradient remains.

**Exercise 36.12.** A sample is correct with probability 0.2. A verifier accepts correct samples with probability 0.8 and wrong ones with probability 0.1. What accuracy does best-of-$`n`$ approach for large $n$? Which helps more, halving the false acceptances or raising the acceptance of correct samples to 1?

*Solution.* Out of 100 samples, 16 correct and 8 wrong ones are accepted, so the limit is $16/24=0.667$. Halving the false acceptances gives $16/20=0.8$. Accepting every correct sample gives $20/28=0.714$. When correct samples are rare, wrong acceptances matter most.

**Exercise 36.13.** Annotators prefer the first of two responses 75% of the time. Find the log-ratio margin that minimizes the DPO loss for $\beta=0.5$, and the one that minimizes the IPO loss for $\tau=0.25$.

*Solution.* For DPO it is $\log(0.75/0.25)/0.5=2\log3=2.197$. For IPO it is $(2\times0.75-1)/(2\times0.25)=1$. If the preference became 100%, the first would be infinite and the second would be 2.

### Interview level

**Exercise 36.14 (coding).** Write the DPO loss starting from the logits of the policy and the reference, the token ids and a mask that marks response tokens. Test it.

*Solution.* The logits at one position predict the next token, so logits, ids and mask must be shifted against each other. The mask of the target decides what counts. Good tests are that equal models give $\log2$, that prompt and padding tokens do not matter, and that no gradient reaches the reference.

```python
import math, torch, torch.nn.functional as F

def response_logp(logits, ids, response_mask):
    # logits (B, T, V); position t predicts token t + 1.
    logp = F.log_softmax(logits[:, :-1].float(), -1)
    picked = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
    keep = response_mask[:, 1:].bool()
    if not keep.any(1).all():
        raise ValueError("a response has no tokens to score")
    return torch.where(keep, picked, 0.).sum(1)

def dpo_from_logits(policy, reference, ids, mask, beta):
    # Each argument is a pair (chosen, rejected).
    pol = [response_logp(z, i, m) for z, i, m in zip(policy, ids, mask)]
    with torch.no_grad():
        ref = [response_logp(z, i, m) for z, i, m in zip(reference, ids, mask)]
    margin = beta * ((pol[0] - ref[0]) - (pol[1] - ref[1]))
    return -F.logsigmoid(margin).mean(), margin

g36 = torch.Generator().manual_seed(0)
ids36 = [torch.randint(0, 7, (2, 6), generator=g36) for _ in range(2)]
mask36 = [torch.tensor([[0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0, 0]])] * 2       # prompt, response, padding
ref36 = [torch.randn(2, 6, 7, generator=g36, requires_grad=True) for _ in range(2)]
pol36 = [z.detach().clone().requires_grad_() for z in ref36]
same, _ = dpo_from_logits(pol36, ref36, ids36, mask36, 0.1)
assert abs(same.item() - math.log(2)) < 1e-6
same.backward()
assert ref36[0].grad is None
used = pol36[0].grad.abs().sum(-1) > 0
assert used.tolist() == [[False, True, True, True, False, False], [False, True, True, False, False, False]]
changed = [i.clone() for i in ids36]; changed[0][:, 0] = 0; changed[0][:, 5] = 3    # prompt and padding ids
assert torch.equal(dpo_from_logits(pol36, ref36, changed, mask36, 0.1)[0], same)
print("DPO from logits: starts at log 2, uses only response targets, no gradient into the reference")
```

The printed mask is worth reading. The first position used is the last prompt token, because it predicts the first response token.

**Exercise 36.15 (coding).** Write the GRPO loss for several groups of the same size. Allow the advantages to be standardized or only centred, and allow the token losses to be averaged per response or divided by one constant. Show what the second choice changes for a long wrong answer.

*Solution.* The advantages are constants for the gradient, and so are the old log-probabilities. The mask must exclude padding and tool output.

```python
def grpo_loss(logp, old_logp, mask, rewards, group, eps=0.2, standardize=True, per_response=True):
    # logp, old_logp, mask: (N, T). rewards: (N,), stored group after group.
    if len(rewards) % group:
        raise ValueError("incomplete group")
    R = rewards.view(-1, group)
    adv = R - R.mean(1, keepdim=True)
    if standardize:
        adv = adv / (R.std(1, unbiased=False, keepdim=True) + 1e-6)
    adv = adv.reshape(-1, 1)
    ratio = (logp - old_logp.detach()).exp()
    term = torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv) * mask
    if per_response:
        return -(term.sum(1) / mask.sum(1)).mean()
    return -term.sum() / (mask.shape[0] * mask.shape[1])                    # one constant for all

mask_g = torch.zeros(4, 100); mask_g[0, :50] = 1; mask_g[1, :10] = 1; mask_g[2, :100] = 1; mask_g[3, :10] = 1
rewards_g = torch.tensor([1., 0., 0., 0.])                                  # response 2 is wrong and long
for per_response in (True, False):
    lp = torch.full((4, 100), -1., requires_grad=True)
    grpo_loss(lp, lp.detach(), mask_g, rewards_g, 4, per_response=per_response).backward()
    print(f"per-response average {per_response}: gradient on a token of the short wrong answer "
          f"{lp.grad[1, 0]:.5f}, of the long one {lp.grad[2, 0]:.5f}")
for constant in (0., 1.):
    lp = torch.full((4, 100), -1., requires_grad=True)
    grpo_loss(lp, lp.detach(), mask_g, torch.full((4,), constant), 4).backward()
    assert torch.count_nonzero(lp.grad) == 0
```

With the average per response, a token of the 100-token wrong answer is pushed down ten times less than a token of the 10-token one. With one constant, the two pushes are equal. Groups whose rewards are all equal give exactly zero.

**Exercise 36.16 (coding).** A first version of a mathematics verifier returns 1 if the correct number appears anywhere in the output. How would a policy exploit it? Write a stricter one.

*Solution.* The policy can list many numbers and be right by accident. The stricter version asks for exactly one marked final answer, parses it as a number without running any code, and compares values rather than strings.

```python
import re
from fractions import Fraction

def strict_reward(output, truth):
    answers = re.findall(r"<answer>(.*?)</answer>", output, re.S)
    if len(answers) != 1 or output.count("<answer>") != 1:
        return 0.
    if not output.rstrip().endswith("</answer>"):
        return 0.
    text = answers[0].strip().replace(",", "")
    if len(text) > 30 or not re.fullmatch(r"[+-]?\d+(\.\d+|/\d+)?", text):
        return 0.
    try:
        return float(Fraction(text) == Fraction(truth))
    except ZeroDivisionError:
        return 0.

lenient = lambda output, truth: float(truth in output)
spam = "It is 1 or 2 or 3 or 4 or 5."
assert lenient(spam, "4") == 1 and strict_reward(spam, "4") == 0
assert strict_reward("Half of one. <answer>0.5</answer>", "1/2") == 1
assert strict_reward("<answer>1</answer><answer>2</answer>", "2") == 0
assert strict_reward("<answer>1/0</answer>", "2") == 0
assert strict_reward("<answer>1,000</answer>", "1000") == 1
print("strict checker: one marked answer, compared by value")
```

This version has limits. Removing commas also accepts a badly placed one such as `1,0`, and it rejects correct answers written in words or with units. Rejections of correct work are errors too: they teach the model that a good solution was bad. Measure both kinds on a sample checked by hand.

**Exercise 36.17 (debugging).** The first logged DPO loss is 0.91 instead of 0.693, with $\beta=0.1$. Training runs without errors. What do you check?

*Solution.* Before any update the policy equals the reference, so each margin must be 0. A mean loss above $\log2$ means that the two models score the same responses differently. The differences may work against the chosen responses, or they may only be scattered: margins of $+2$ and $-2$ average to zero, and their mean loss is still $1.127$. Run the same batch through both models with dropout off and compare the sums token by token. The first token that differs usually shows the cause: another chat template, a missing end token, truncation on one side, a wrong mask, reference values stored in a different order, or the wrong reference checkpoint. A loss of exactly 0.693 is necessary and not sufficient. A mask that drops every token would also give it, so check the number of scored tokens too.

**Exercise 36.18 (debugging).** In a GRPO run with groups of 8, average reward rose from 0.50 to 0.97 and then stopped. Response length keeps growing, 30% of the responses reach the length limit and scores on held-out problems no longer improve. Explain what the numbers say and what you would change.

*Solution.* If prompts were all solved with probability 0.97, a group would be mixed with probability $1-0.97^8-0.03^8=0.216$. Almost four groups in five give no signal from the reward, and those that do contain a rare failure. The training set has become too easy. The standard deviation of a group with one failure is 0.331, so that one response has an advantage of $-2.65$, and a mistake by the checker in such a group is amplified.

The growing length needs its own check. Look at whether the extra text changes any answers, and at how truncated responses are scored. A truncated response has no final answer, so it is marked wrong even if the reasoning was going well. Compare length for right and wrong answers, and test whether the loss is averaged per response. Then bring in harder prompts, drop those that are always solved, and choose the checkpoint on held-out problems at a fixed token budget.

**Exercise 36.19 (design).** Choose among DPO, PPO with a reward model and GRPO for these three projects: a support assistant with 50,000 preference pairs and a small budget; a mathematics model with checkable answers; and an agent that takes 40 steps and receives useful feedback at most of them.

*Solution.* For the assistant, begin with DPO after SFT. The data exist, there is no checker, and no generation is needed during training. Validate on new responses, and collect a second round of pairs from the new model if it has moved far from the data. For mathematics, use GRPO with a verifier, after confirming that the model solves a useful share of the problems at least sometimes. For the agent, a critic becomes attractive. A single number for 40 steps does not say which step mattered, and running whole groups of long episodes from the same start is costly. PPO with a value function can use the feedback at each step. These are starting points. If the critic cannot predict well, or if the group is cheap to run, the last choice may change.

**Exercise 36.20 (design).** You suspect that your coding model has learned to fool the unit tests. How do you find out, how many accepted solutions must you read, and what do you do next?

*Solution.* Keep a second set of tests that the reward never uses, and follow the gap between the two pass rates during training. A gap that grows is the clearest warning. Run accepted solutions in a clean environment where test files cannot be changed. Then read samples. If a fraction 0.01 of the accepted solutions are exploits, a random sample of $n$ contains at least one with probability $1-0.99^n$. This reaches 95% at $n=299$. Reading 30 would miss them 74% of the time, so random reading should be combined with searching for known signs: test names in the code, exits before the tests, and special cases for the test inputs.

When an exploit is found, fix the checker, score the stored solutions again, and return to a checkpoint from before the exploit became common. Continuing from the damaged policy with a repaired reward is possible, but the behaviour has to be unlearned.

**Exercise 36.21 (systems).** Each GRPO step uses 256 prompts, 8 responses per prompt and 2,000 tokens per response on average. Assume that a GPU generates 4,000 tokens per second in total and that one sequence advances at 50 tokens per second. You have 32 GPUs for generation, and the longest response has 16,000 tokens. How long does generation take?

*Solution.* The total is $256\times8\times2{,}000=4.10$ million tokens, or $1{,}024$ GPU-seconds. Spread over 32 GPUs it is 32 seconds. The longest response, however, needs $16{,}000/50=320$ seconds, because its tokens must come one after another. A step that waits for every response takes at least 320 seconds, and the GPUs are idle for about 90% of it. More GPUs would not help. A length limit, starting the next batch while the last responses finish, and training on slightly older samples would. Dropping the slow responses is dangerous, because it removes long solutions, which are often those of the hardest problems.

**Exercise 36.22 (math).** Prove that the leave-one-out baseline gives an unbiased gradient. Then, for binary rewards, find the expected gradient when the centred rewards are divided by the group standard deviation, and compare prompts of different difficulty.

*Solution.* Let $g_i$ be the score of response $i$ and $\bar R_{-i}$ the mean reward of the others. The responses are independent and $\mathbb E[g_i]=0$, so $\mathbb E[g_i\bar R_{-i}]=\mathbb E[g_i]\thinspace\mathbb E[\bar R_{-i}]=0$. Subtracting the baseline therefore leaves $\mathbb E[g_iR_i]$, the true gradient.

For the second part, let the policy have a single logit, with success probability $p$. The score is $1-p$ for a success and $-p$ for a failure, and the true gradient is $p(1-p)$. Suppose $k$ of the $G$ responses succeed, and write $s_k$ for the group standard deviation, $\sqrt{(k/G)(1-k/G)}$. The advantages sum to zero, so the average of score times advantage does not depend on $p$ and equals

```math
\frac1G\sum_i(R_i-p)\frac{R_i-\bar R}{s_k}=\frac{s_k^2}{s_k}=s_k.
```

The expected update is therefore $\mathbb E[s_k]$, the average group standard deviation. With very large groups it approaches $\sqrt{p(1-p)}$ instead of $p(1-p)$. Relative to the true gradient, a prompt with $p=0.05$ is then boosted $2.29$ times more than one with $p=0.5$. With $G=16$ the factor is $1.69$, and with $G=4$ it is only $1.06$. For $G=2$ and $G=3$ all mixed groups have the same standard deviation, so the division is a constant and there is no reweighting at all.

**Exercise 36.23 (math).** Derive the IPO optimum $h^\star=(2p-1)/(2\tau)$. Then show that a bounded margin does not bound the KL of the policy, using three responses with reference probabilities $(0.4,0.4,0.2)$.

*Solution.* Write $c=1/(2\tau)$. The expected loss is $p(h-c)^2+(1-p)(h+c)^2$. Its derivative is $2p(h-c)+2(1-p)(h+c)=2h-2c(2p-1)$, which is zero at $h=c(2p-1)$. The second derivative is $2>0$, so this is the minimum.

Now compare two policies on the first two responses, which are the only ones in the data. The policy $(0.533,0.267,0.2)$ has margin $\log2$. So does $(0.02,0.01,0.97)$, because the first is again twice the second and the reference treated them equally. The IPO loss cannot tell them apart. Their KL divergences from the reference are $0.045$ and $1.43$. The second policy almost always gives the third response, about which nobody was asked.

**Exercise 36.24 (research judgment).** A report says that RL raised accuracy on a benchmark from 0.40 to 0.55 and concludes that the model learned to reason better. The base model wrote 1,000 tokens per problem and the new one writes 4,000. There are 400 problems and one training run. What would you ask for?

*Solution.* First, the size of the effect. The standard errors are about 0.024 and 0.025, so the gain of 0.15 is well above the noise from the problems. A paired comparison on the same problems is better still. It says nothing about variation between training runs, which needs more than one seed.

Second, the budget. Four samples of the base model cost the same as one answer of the new model. Compare them with majority voting, or with a verifier that would also be available in use. If this already gives 0.55, RL has saved no compute, although it may still be simpler to deploy.

Third, the meaning of "better". Report pass@$`k`$ for both models for several values of $k$. A gain at $k=1$ that disappears at large $k$ points to a more reliable use of solutions the base model already had. Fourth, controls: check whether the problems or close copies were in the training data, test on new problems written after the data were collected, and train a control with random rewards. If the control also improves, part of the gain does not come from the information in the reward. No single test settles the claim, but together they separate more tokens, sharpening, leakage and new ability.

The next block checks the numbers in the worked examples and in these exercises.

```python
def reasoning_worked_numbers():
    import math
    import numpy as np
    sig = lambda z: 1 / (1 + math.exp(-z))
    close = lambda a, b, tol=6e-4: np.allclose(a, b, atol=tol, rtol=0)
    kl = lambda a, b: float(np.sum(np.array(a) * np.log(np.array(a) / np.array(b))))
    # One DPO step on three logits.
    ref = np.array([.4, .2, .4]); new = ref * np.exp([.5, -.5, 0]); new /= new.sum()
    margin = math.log(new[0] / ref[0]) - math.log(new[1] / ref[1])
    assert close(new, [.559, .103, .339]) and close(margin, 1) and close(-math.log(sig(margin)), .313)
    assert close([sig(-math.log(1.5)), sig(-math.log(9)), sig(math.log(9))], [.4, .1, .9])
    # Step scores, voting, expert iteration.
    assert close([.9 * .9 * .5, 2.3 / 3, .9 ** 10, 1 - .7 ** 3], [.405, .767, .349, .657])
    vote = lambda p: p ** 3 + 3 * p ** 2 * (1 - p); assert close([vote(.6), vote(.4)], [.648, .352])
    assert close([50 * (1 - .5 ** 4), 30 * (1 - .9 ** 4), 12 / 112], [46.875, 10.317, .107])
    # GRPO by hand.
    adv = lambda R, d=None: (np.array(R) - np.mean(R)) / np.std(R)
    a = adv([1., 0, 0, 0]); assert close(a, [1.732, -.577, -.577, -.577])
    assert close([1.3 * a[0], 1.2 * a[0], 1.3 * a[1], 1.2 * a[1]], [2.252, 2.078, -.751, -.693])
    # Variational example.
    q, r = np.array([.5, .3, .2]), np.array([0., 1., 2.]); w = q * np.exp(r); Z = w.sum(); best = w / Z
    assert close(w, [.5, .815, 1.478]) and close(Z, 2.793) and close(best, [.179, .292, .529])
    assert close(r - np.log(best / q), 1.027) and close([q @ r, kl(q, best)], [.7, .327])
    gw, gl = np.array([1, 0]), np.array([2, 1]); assert gw @ (gw - gl) == -1 and gl @ (gw - gl) == -3
    # IPO against DPO, SimPO, ORPO, KTO.
    assert close([sig(-3), sig(-5), sig(-6)], [.047, .0067, .0025])
    assert close([-math.log(sig(2 * .3 - .5)), -math.log(.6), -1.1 * math.log(.6)], [.644, .511, .562])
    assert close([sig(math.log(1.5)), sig(-math.log(1.5))], [.6, .4])
    # Verifier, shaping, win rate.
    assert close(27 / 41, .659) and close(np.diff([.2, .5, .4, .9]), [.3, -.1, .5])
    se = math.sqrt(.24 / 200); assert close([se, .6 - 1.96 * se, .6 + 1.96 * se], [.035, .532, .668])
    # Squeezing: the first-order rule against a finite difference.
    p = np.array([.6, .3, .08, .02]); e = np.array([0, 0, 0, 1.]); step = 1e-6
    z = np.log(p) - step * (e - p); moved = np.exp(z) / np.exp(z).sum()
    assert close(p @ p, .4568, 1e-9) and close((np.log(moved / p) / step)[:3], [.163, -.137, -.357])
    # Displacement in two dimensions.
    W = np.array([[1, 0], [.8, -.6], [0, 3]]); d = W[0] - W[1]
    assert close((W - W.mean(0)) @ d, [-.4, -.8, 1.2])
    # Coverage of pairs and the preference cycle.
    assert close([1 - .99 ** 2, 1 - .7 ** 2], [.0199, .51])
    pref = np.array([[1/2, 2/3, 1/3], [1/3, 1/2, 2/3], [2/3, 1/3, 1/2]]); assert close(pref.mean(0), .5)
    # Beta(1, 1) failure rate, and the effect of ten times more samples for a = 0.4.
    beta_fn = lambda x, y: math.exp(math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y))
    assert close([beta_fn(1, 1 + k) / beta_fn(1, 1) for k in (1, 9, 99)], [.5, .1, .01]) and close(1 - 10 ** -.4, .602)
    solved = {n: 2 - .5 ** n - .9 ** (4 - n) for n in range(5)}
    assert max(solved, key=solved.get) == 3 and close([solved[3], solved[2]], [.975, .94])
    # Exercises.
    assert close([-math.log(sig(.3)), sig(-.3)], [.554, .426])
    R = np.array([1, .5, 0, .5]); assert close(adv(R), [1.414, 0, -1.414, 0]) and close(adv(2 * R + 3), adv(R))
    assert close(R - (R.sum() - R) / 3, [2/3, 0, -2/3, 0])
    clipped = lambda A, u: min(u * A, min(max(u, .8), 1.2) * A)
    assert close([clipped(1, 1.3), clipped(1, .7), clipped(-1, 1.3), clipped(-1, .7)], [1.2, .7, -1.3, -.8])
    assert close([16 / 24, 16 / 20, 20 / 28, 2 * math.log(3)], [.667, .8, .714, 2.197])
    assert close(1 - .97 ** 8 - .03 ** 8, .216) and close(adv([1.] * 7 + [0.])[-1], -2.65, .005) and close(np.std([1.] * 7 + [0.]), .331)
    n = math.ceil(math.log(.05) / math.log(.99)); assert n == 299 and close(.99 ** 30, .74, .001)
    assert close((math.log(1 + math.exp(2)) + math.log(1 + math.exp(-2))) / 2, 1.127)
    assert 256 * 8 * 2000 / 4000 == 1024 and 1 - 32 / 320 == .9
    # Expected standardized update divided by the true gradient, relative to p = 0.5.
    def boost(p, G):
        return sum(math.comb(G, k) * p ** k * (1 - p) ** (G - k) * math.sqrt(k / G * (1 - k / G)) for k in range(G + 1)) / (p * (1 - p))
    relative = [boost(.05, G) / boost(.5, G) for G in (2, 3, 4, 16)]
    assert close(relative, [1, 1, 1.058, 1.689]) and close(math.sqrt(.25 / .0475), 2.29, .006)
    base = [.4, .4, .2]; assert close([kl([.5333333, .2666667, .2], base), kl([.02, .01, .97], base)], [.045, 1.435], .001)
    assert close([math.sqrt(.24 / 400), math.sqrt(.55 * .45 / 400)], [.024, .025])
    print("worked numbers agree; standardization boost of p=0.05 over p=0.5 for G = 2, 3, 4, 16:", np.round(relative, 2).tolist())
reasoning_worked_numbers()
```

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
