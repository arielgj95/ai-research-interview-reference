# Supervised fine-tuning, reward models, and RLHF

A pretrained language model predicts internet text; an assistant must follow instructions, hold conversations, use tools, refuse harmful requests, and express its knowledge honestly. Post-training bridges the gap. The classical pipeline (Ouyang et al., 2022) has three stages: supervised fine-tuning (SFT) on demonstrations, training a reward model on human preference comparisons, and optimizing the policy against the reward model with PPO under a KL penalty to the SFT model (RLHF). This chapter develops each stage with the implementation details that determine whether it works: loss masking and normalization, chat templates, packing, parameter-efficient fine-tuning, the Bradley-Terry reward model and its biases, overoptimization, the KL-regularized objective and its closed-form solution, and the many indexing and normalization bugs of PPO for language models. Direct preference optimization, reasoning RL, and evaluation follow in Chapter 36.

## Supervised fine-tuning

### SFT is maximum likelihood on demonstrations

Given prompts $x$ and target responses $y=(y_1,\ldots,y_T)$ written by humans or by a stronger model, SFT minimizes the negative log-likelihood of the responses:

$$
\mathcal{L}_{\text{SFT}}(\theta)=-\mathbb{E}_{(x,y)}\sum_{t=1}^T\log\pi_\theta(y_t\mid x,y_{<t}).
$$

It is the same next-token objective as pretraining, applied to curated data, trained with teacher forcing so all response positions are computed in one forward pass (Chapter 15). At generation time the model conditions on its own outputs, so errors can compound (exposure bias), more so for long responses; SFT has no mechanism to penalize bad outputs, only to imitate good ones.

**Assistant-only loss.** The loss is computed only on response tokens; prompt, system, and user tokens are masked out (their label set to an ignore index such as $-100$). Training on prompts would teach the model to generate user turns. The prompt still influences training: its tokens pass through the network and receive gradients through attention from response positions, so prompt embeddings and representations are trained indirectly. In multi-turn conversations, loss is applied to every assistant turn (or only the last, a design choice), and labels are the inputs shifted by one, with masking applied after the shift so that the first response token is predicted from the last prompt token.

**Loss normalization is not a detail.** Averaging the per-token loss within each sequence and then across sequences gives each example equal weight regardless of length; summing over all response tokens in the batch and dividing by the total token count gives each token equal weight, so long responses dominate. The two produce different models (the first upweights short responses' tokens). With gradient accumulation or data parallelism, the denominator must be the global token count across microbatches and devices, not each microbatch's own count, or the effective weighting depends on how the batch was split (Chapter 2). A batch in which every label is masked (a prompt longer than the context, truncated responses) gives a zero denominator and NaN loss; guard against it.

### Chat templates and special tokens

Conversations are serialized with a chat template that marks roles and turn boundaries with special tokens, for example `<|im_start|>user ... <|im_end|>`. The template used in training must match the one used in inference exactly, including whitespace and newlines, because a mismatch puts the model in an unfamiliar context and degrades it silently. The end-of-turn token must be included in the loss so that the model learns when to stop; a model never trained to emit it rambles until the length limit. System prompts set behaviour for a whole conversation and must appear in training data with the variety expected in deployment. Adding new special tokens requires resizing the embedding matrix and output head; new embeddings are usually initialized to the mean of existing embeddings rather than randomly, which avoids large initial logits, and with tied embeddings both uses change together.

### What SFT teaches

**Instruction tuning versus task fine-tuning.** Fine-tuning on one task (sentiment classification) specializes a model; instruction tuning on a diverse mixture of tasks phrased as natural-language instructions (FLAN, T0) teaches the general skill of following instructions and improves zero-shot performance on unseen tasks. Diversity and quality of instructions matter more than quantity: a few thousand carefully chosen examples can produce a capable assistant from a strong base model (LIMA; Zhou et al., 2023), supporting the view that SFT mostly reshapes the model's output distribution toward a format and style, selecting behaviours the base model already has (support shaping), rather than teaching new knowledge.

**The model imitates artifacts.** SFT reproduces everything in the demonstrations: length, tone, hedging, formatting habits, factual errors, and hallucinated confidence. If demonstrations state facts the base model does not know, SFT teaches the model to produce confident statements beyond its knowledge, which is one hypothesized source of hallucination (Gekhman et al., 2024). Demonstrations should be within the model's capability or teach uncertainty explicitly.

**Synthetic data and distillation.** Most modern SFT data is generated by stronger models, with human review or automated filtering. SFT on a teacher's outputs is sequence-level knowledge distillation (Chapter 45). Rejection-sampling fine-tuning generates several responses per prompt from the current model, keeps those that pass a verifier or score highest under a reward model, and fine-tunes on them; it is a simple and effective form of policy improvement (expert iteration), and it underlies self-improvement loops for reasoning (Chapter 36). Repeated self-training on unfiltered or weakly filtered outputs can collapse diversity and amplify errors.

**What SFT cannot do.** SFT can only increase the probability of demonstrated responses; it cannot directly push down a bad response unless the bad response is used as a negative, which requires a different objective (unlikelihood training, preference optimization). With multiple valid responses for a prompt, SFT on all of them trains the model toward their mixture, which is correct for diverse tasks but can blur style.

### Forgetting and regularization

Fine-tuning can degrade capabilities not represented in the fine-tuning data (catastrophic forgetting): coding ability after chat fine-tuning, multilingual ability after English-only tuning, or general knowledge after narrow domain tuning. Mitigations include mixing pretraining or general instruction data into the fine-tuning mixture, low learning rates and few epochs (typically 1 to 3), parameter-efficient methods that change fewer weights, and regularizing toward the base model. An L2 penalty on the parameter difference $\Vert\theta-\theta_0\Vert^2$ and a KL penalty on output distributions $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_0)$ are different: the first treats all parameters equally, the second constrains behaviour, allowing large parameter changes that do not affect outputs. Capability regression tests on a fixed suite (coding, math, multilingual, safety) should run on every fine-tuned checkpoint. Overfitting shows as training loss falling while held-out response loss rises, memorized phrasings, and reduced output diversity.

### Efficient batching

Conversations vary in length by orders of magnitude, and padding every sequence to the batch maximum wastes compute. Length bucketing groups similar lengths; token-budget batching fills each batch up to a token limit rather than a fixed count of sequences. Sequence packing concatenates several conversations into one row of the maximum length. Packing requires a block-diagonal causal attention mask so that conversations cannot attend to each other; inserting an end-of-sequence token between them is not enough, since causal attention still lets later conversations see earlier ones. Position IDs should restart at each conversation for RoPE, labels must be masked at boundaries, and variable-length attention kernels (FlashAttention's varlen interface) implement the block-diagonal mask without materializing it. Packing's savings are smaller than the token count suggests when attention dominates, because attention cost is quadratic per conversation, not per row.

**Truncation.** Truncating a response without its end token teaches the model to stop mid-sentence or not to stop; drop or specially handle such examples. Truncating the prompt from the left loses the system prompt; conversation windowing should keep the system prompt and the most recent turns.

### Tool use, function calling, and safety data

Tool-use SFT teaches the model to emit structured calls in an exact format (a JSON schema, a special token sequence), to read tool results inserted into the context, and to continue. Formatting must be exact because a parser, not a human, consumes the output; constrained decoding can enforce it at inference (Chapter 33). Training data include when to call tools, when not to, how to handle errors, and multi-step chains. Instruction hierarchy data teach the model to prioritize system instructions over user instructions, and both over instructions appearing in tool outputs or retrieved documents, a defence against prompt injection (Chapter 37). Safety SFT teaches refusals of harmful requests; too many refusal examples, or refusals triggered by surface features, cause over-refusal of benign requests ("how do I kill a Python process?"), a distributional bias that must be measured with benign look-alike prompts.

### Parameter-efficient fine-tuning

**Full fine-tuning** updates all parameters, requiring gradients and optimizer states for every weight. For a 70B model with bf16 weights and gradients, fp32 master weights, and fp32 Adam moments, that is $70\times10^9\times16$ bytes $\approx1.1$ TB for model states alone, before activations, so it needs dozens of GPUs with ZeRO-3 or FSDP sharding (Chapter 41).

**LoRA** (Hu et al., 2022) freezes the pretrained weight $W_0\in\mathbb{R}^{d\times k}$ and learns a low-rank update:

$$
h=W_0x+\frac{\alpha}{r}BAx,\qquad A\in\mathbb{R}^{r\times k},\ B\in\mathbb{R}^{d\times r},\ r\ll\min(d,k).
$$

$A$ is initialized randomly (Kaiming-uniform or Gaussian) and $B$ to zero, so the update is exactly zero at the start and training begins from the pretrained model; if both were random, the model would start perturbed, and if both were zero, the gradients of both would be zero (since $\partial/\partial A$ involves $B$ and vice versa), and nothing would learn. The scaling $\alpha/r$ keeps the update's magnitude roughly independent of the rank, so learning rates transfer across ranks (rsLoRA argues for $\alpha/\sqrt r$ at large ranks). Only $A$ and $B$ receive gradients and optimizer states: for $d=k=8192$ and $r=16$, $2\cdot8192\cdot16=262{,}144$ parameters per matrix against 67 million. After training, $W_0+\frac\alpha rBA$ can be merged into one matrix, so inference has no extra cost; or several adapters can be kept separately and swapped per request on a shared base model.

LoRA is applied to attention projections and often to MLP matrices; applying it to all linear layers usually works best. Rank selection trades capacity against cost: ranks of 8 to 64 suffice for many instruction-tuning tasks, while tasks that require new knowledge or large behaviour changes benefit from higher ranks or full fine-tuning. LoRA learns less and forgets less than full fine-tuning (Biderman et al., 2024).

**QLoRA** (Dettmers et al., 2023) stores the frozen base model in 4-bit NF4 format (a quantization grid matched to normally distributed weights, Chapter 45), applies double quantization to the quantization constants, dequantizes to bf16 on the fly for each matrix multiplication, trains LoRA adapters in bf16, and uses paged optimizers to absorb memory spikes. A 65B model can then be fine-tuned on a single 48 GB GPU. Gradients flow through the frozen quantized weights into the adapters; the base model's quantization error is fixed and the adapters partly compensate for it.

Other methods include prefix and prompt tuning (learning continuous vectors prepended to the input or to each layer's keys and values), adapters (small bottleneck MLPs inserted into each block), and $\mathrm{IA}^3$ (learned scaling vectors on activations). LoRA dominates because it adds no inference latency after merging.

### Dataset construction and monitoring

Deduplicate examples and near-duplicate prompts, split evaluation data by source and time to avoid leakage, and weight data sources deliberately: a mixture weight is not the same as a dataset size, since upsampling a small high-quality source repeats it and risks memorization. Track per-source loss, response length distributions, refusal rates, and format compliance. Tokenization must be deterministic and identical across training and serving, including normalization and special-token handling. The temperature used at inference interacts with SFT: a model fine-tuned on deterministic-looking data may need lower temperatures, and SFT tends to shift a model's length preferences toward the demonstrations.

## Reward modelling

### Preference data and the Bradley-Terry model

Writing ideal responses is expensive and limited by the writer's ability; comparing two responses is easier and scales to tasks where humans cannot produce the best answer but can recognize a better one. Preference data consist of a prompt $x$ and two responses with a label for which is preferred: $(x,y_w,y_l)$, "winner" and "loser". The Bradley-Terry model assumes each response has a latent quality $r(x,y)$ and

$$
P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big)=\frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}}.
$$

A reward model $r_\phi$, typically the SFT model with its language-model head replaced by a scalar head reading the hidden state at the final token, is trained by maximum likelihood:

$$
\mathcal{L}_{\text{RM}}(\phi)=-\mathbb{E}_{(x,y_w,y_l)}\Big[\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\Big].
$$

It is logistic regression on reward differences. Only differences matter: adding a constant to every reward for a prompt leaves the likelihood unchanged, so absolute reward values are not identified, and rewards for different prompts are on arbitrary relative scales. With $K$ responses ranked per prompt, all $\binom K2$ pairs can be used (counting each prompt once to avoid overweighting), or a Plackett-Luce listwise likelihood. Soft labels (the fraction of annotators preferring $y_w$, or a strength rating) replace hard labels in the cross-entropy.

The gradient pushes $r(y_w)$ up and $r(y_l)$ down with weight $1-\sigma(\Delta r)$, the model's current probability of getting the pair wrong, so confidently correct pairs contribute little. Both responses are processed by the same network, usually in one batch.

### Preferences are not ground truth

Annotators disagree (agreement between experts is often 60% to 75% on hard comparisons), have their own biases, and respond to the interface. Position bias favours the first or second response shown; randomize order. Length bias favours longer, more detailed responses even when they are not better. Annotators can be swayed by confident tone, formatting, and apparent expertise, and they often cannot verify factual correctness, so preference data reward plausibility over truth. Sycophancy, agreeing with the user's stated views, is rewarded by annotators who prefer agreement. A reward model learns all of these regularities, and because RL then optimizes against it, the policy amplifies them: RLHF-trained models are often longer, more hedged, and more sycophantic than their SFT models. Preferences can also be intransitive across annotators (A over B, B over C, C over A), which no scalar reward can represent; pairwise preference models or game-theoretic formulations (Nash learning from human feedback) avoid assuming a scalar utility.

**Collection practices.** Rubrics define what "better" means (helpfulness, honesty, harmlessness, with priorities); gold questions with known answers measure annotator reliability; multiple labels per pair estimate agreement; candidate responses should come from the policy being trained (on-policy), since a reward model trained on responses from other models may be inaccurate on the policy's outputs; responses should be sampled at a temperature that gives meaningful variation. Same-model pairs teach fine distinctions; cross-model pairs teach broad quality differences. Deterministic validators (unit tests, exact-match checks, schema validation) should replace learned rewards wherever they apply.

### Evaluating reward models

Pairwise accuracy on held-out preference data measures ranking; typical values are 65% to 75%, bounded above by annotator agreement. Calibration matters too, since $\sigma(\Delta r)$ is used as a probability in some methods: check reliability diagrams and fit a temperature. Held-out splits should be by prompt and by time, since a reward model evaluated on prompts seen in training overestimates its accuracy. Static accuracy measures performance on the training distribution; the policy will generate a different distribution, so adversarial evaluation (responses generated by the optimized policy, responses with injected flaws, length-controlled pairs) is more informative. Benchmarks such as RewardBench probe specific capabilities (chat, reasoning, safety, refusals).

### Overoptimization

A reward model is a learned proxy. Optimizing a policy against it first improves true quality, then, as the policy moves into regions where the proxy is wrong, true quality peaks and declines while the proxy reward keeps rising. Gao, Schulman, and Hilton (2023) measured this with a large "gold" reward model standing in for humans: gold reward as a function of the KL divergence $d=\sqrt{D_{\mathrm{KL}}(\pi\Vert\pi_{\text{ref}})}$ followed approximately $d(\alpha-\beta\log d)$ for RL and $d(\alpha-\beta d)$ for best-of-$n$, rising then falling, with larger reward models overoptimized more slowly. The mechanism is the optimizer's curse: selecting the outputs with the highest estimated reward selects those whose estimation error is most positive. This is Goodhart's law (Chapter 30), and it is expected, not a sign of a bug.

**Best-of-$n$ as policy improvement.** Sample $n$ responses and return the one with the highest reward. Its KL divergence from the base policy is $\log n-\frac{n-1}{n}$ (Stiennon et al., 2020), a useful scale for comparing optimization strength. Best-of-$n$ needs no training, is robust, and is a strong baseline; distilling best-of-$n$ outputs into the policy by SFT (rejection sampling) amortizes its inference cost.

**Mitigations.** The KL penalty to the reference model (below) limits how far the policy moves. Reward-model ensembles with pessimistic aggregation (minimum or mean minus standard deviation) penalize regions where members disagree, though members trained on the same data from different seeds can share errors, so diversity of data or architecture helps. Length penalties or length-controlled rewards counter verbosity. Retraining the reward model on fresh preference data collected from the current policy (iterative RLHF) corrects its errors where the policy now operates, at the risk of a loop that chases its own outputs. Reward clipping and normalization (whitening rewards per batch, or centering per prompt) keep RL stable.

### Variants

**RLAIF and constitutional AI.** AI feedback replaces human labels: a strong model, guided by a written set of principles (a constitution), compares responses or critiques and revises them (Bai et al., 2022). It scales cheaply and makes criteria explicit; it inherits the judge model's biases (position, length, self-preference) and must be validated against human judgments. An LLM judge can serve directly as a reward model, scoring responses with a prompt, without training.

**Process reward models** score each step of a reasoning chain rather than only the final answer, giving denser credit assignment; outcome reward models score only the final result. An outcome reward can reward a lucky answer reached by wrong reasoning. PRMs support search over reasoning steps (Chapter 36).

**Verifiable rewards** come from checking: unit tests for code, exact answers for math, compilers, formal proof checkers. They resist hacking better than learned rewards, though not perfectly (tests can be gamed, answer extraction can be fooled).

**Composite rewards** combine helpfulness, safety, format, and length terms. Weighting them is a policy decision, and the sum can be dominated by whichever component is easiest to increase. Separate safety reward models with constraints (constrained RL with a cost threshold) avoid trading safety for helpfulness through a single weight.

**Personalization and pluralism.** A single reward model averages over annotators with different preferences; conditioning the reward on user attributes or modelling a distribution of preferences supports personalization, with risks of reinforcing filter bubbles.

## RLHF with PPO

### The objective

Starting from the SFT model as both the initial policy $\pi_\theta$ and a frozen reference $\pi_{\text{ref}}$, RLHF maximizes reward minus a KL penalty:

$$
\max_\theta\ \mathbb{E}_{x\sim\mathcal{D},\thinspace y\sim\pi_\theta(\cdot\mid x)}\big[r_\phi(x,y)\big]-\beta\thinspace \mathbb{E}_x\Big[D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\thinspace \Vert\thinspace \pi_{\text{ref}}(\cdot\mid x)\big)\Big].
$$

The KL term keeps the policy close to the reference: it prevents the policy from drifting into regions where the reward model is unreliable, preserves fluency and capabilities learned in pretraining and SFT, and maintains diversity. $\beta$ (typically 0.01 to 0.1) sets the strength. This is a reverse KL from the policy's perspective, mode-seeking (Chapter 3): the policy may concentrate on a subset of the reference's behaviours.

**Closed-form optimal policy.** For each prompt, the objective is $\mathbb{E}_{y\sim\pi}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi\Vert\pi_{\text{ref}})$. Exactly as for SAC's soft policy (Chapter 30), with the reference policy replacing the uniform measure,

$$
\pi^\ast(y\mid x)=\frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\big(r(x,y)/\beta\big),\qquad Z(x)=\sum_y\pi_{\text{ref}}(y\mid x)e^{r(x,y)/\beta}.
$$

*Derivation.* $\mathbb{E}_\pi[r]-\beta\mathbb{E}_\pi[\log\frac{\pi}{\pi_{\text{ref}}}]=-\beta\thinspace \mathbb{E}_\pi\big[\log\frac{\pi}{\pi_{\text{ref}}e^{r/\beta}}\big]=-\beta D_{\mathrm{KL}}(\pi\Vert\pi^\ast)+\beta\log Z$, maximized by $\pi=\pi^\ast$. $\square$ The optimal policy reweights the reference by exponentiated reward, a tempered Bayesian posterior with the reference as prior and $e^{r/\beta}$ as likelihood. It cannot be sampled directly, because $Z(x)$ sums over all possible responses, which is why RL is used. Taking logs and rearranging, $r(x,y)=\beta\log\frac{\pi^\ast(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)$, which is the starting point of DPO (Chapter 36). The KL regularization explains why RLHF preserves fluency: the optimal policy changes the reference's probabilities only by factors depending on reward, never introducing text the reference finds impossible.

### Token-level formulation

The response is generated one token at a time, so RLHF is an episodic MDP: the state is $(x,y_{<t})$, the action is $y_t$, transitions are deterministic concatenation, and the episode ends at the end-of-sequence token or a length limit. The reward model gives one scalar at the end. The KL penalty decomposes over tokens, since $\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}=\sum_t\log\frac{\pi_\theta(y_t\mid x,y_{<t})}{\pi_{\text{ref}}(y_t\mid x,y_{<t})}$. The standard implementation shapes the per-token reward as

$$
r_t=-\beta\Big(\log\pi_{\text{old}}(y_t\mid s_t)-\log\pi_{\text{ref}}(y_t\mid s_t)\Big)+\mathbf 1[t=T]\thinspace r_\phi(x,y),
$$

with the reward model's score added only at the final token, and then runs PPO with GAE (Chapter 29) over tokens. The sampled log-ratio is an unbiased estimate of the per-token KL contribution under the sampling policy, but it is noisy and can be negative for individual tokens; the exact per-token KL, $\sum_v\pi_\theta(v\mid s_t)\log\frac{\pi_\theta(v\mid s_t)}{\pi_{\text{ref}}(v\mid s_t)}$, requires both full vocabulary distributions at each position, which is expensive but feasible from logits. Alternative estimators ($k_2=\frac12(\log r)^2$, $k_3=r-1-\log r$) trade bias and variance (Chapter 29).

**Two different "old" policies.** The reference policy $\pi_{\text{ref}}$ is the frozen SFT model, defining the KL penalty. The old policy $\pi_{\text{old}}$ is the policy that generated the current batch, defining PPO's importance ratio; it changes every iteration. Confusing them is a common bug.

### The four models and the PPO loop

Classical RLHF holds four large networks: the policy (trained), the value model or critic (trained, often initialized from the reward model), the reference model (frozen), and the reward model (frozen). Each iteration: sample a batch of prompts; generate responses with the policy (inference with a KV cache, often the bottleneck); compute rewards with the reward model, reference log-probabilities with the reference model, and old log-probabilities and values with the policy and critic (forward passes only, so frozen models can be quantized and their outputs precomputed per rollout as per-token scalars); compute shaped rewards, advantages with GAE over response tokens, and returns; then run a few PPO epochs over the batch, recomputing current log-probabilities and values with forward and backward passes over full sequences. Memory pressure from four models motivated LoRA-based RLHF (sharing a frozen base among policy, reference, and value with separate adapters), offloading, and critic-free methods.

### Implementation details that matter

**Indexing.** In a concatenated prompt-response sequence, the logit at position $i$ predicts token $i+1$. The log-probability of response token $y_t$ at absolute position $p$ comes from the logits at position $p-1$. Values are typically read at the positions whose hidden states precede each response token. An off-by-one shift misaligns rewards, values, and log-probabilities with the actions they belong to and silently breaks learning. Unit tests should check that the policy's log-probabilities of its own generated tokens match those recorded during generation (with dropout disabled and the same precision), and that the KL between policy and reference is exactly zero at the first iteration.

**Masks and padding.** Response masks must exclude prompt tokens and padding from losses, advantage normalization, and KL sums. Left padding for generation and right padding for training must be reconciled, with position IDs computed from attention masks (Chapter 17). Advantage whitening must use only valid tokens, and in distributed training their global statistics.

**End of sequence.** A response truncated at the length limit has no end-of-sequence token; giving it the reward model's score as if it were complete rewards rambling. A fixed penalty for missing end-of-sequence tokens, or scoring truncated responses as failures, discourages it. Truncation here is not like a time limit in an MDP (Chapter 27): the episode was cut off by the system and the response is genuinely incomplete.

**Reward normalization.** Reward scores vary by prompt (some prompts admit uniformly higher-scoring responses), and their scale affects the effective learning rate and the balance with the KL term. Whitening rewards across the batch, or subtracting a per-prompt baseline (the mean score of several responses to the same prompt, which also motivates GRPO), stabilizes training. PPO can tolerate prompt-dependent offsets because the critic learns them, but a poor critic turns them into advantage noise.

**Normalization of the policy loss.** Averaging the PPO loss over tokens weights long responses more; averaging per sequence then over the batch weights responses equally. Prompt tokens must not enter the denominator.

**Common bugs.** KL with the wrong sign (rewarding divergence). The reward model's score added at every token instead of only the last. The reward model or reference left in training mode with dropout active, making scores noisy. Double-counting the KL, once in the shaped reward and again as a loss term. Different chat templates or stop tokens between policy, reference, and reward model. Sampling randomness or temperature in generation not matched in the log-probability computation, which makes ratios differ from 1 at the first epoch.

**Adaptive KL control.** Instead of a fixed $\beta$, adjust it to keep the measured KL near a target: increase $\beta$ when KL exceeds the target, decrease it otherwise, proportionally to the relative error (Ziegler et al., 2019). The target KL itself is a product decision about how far from the SFT model the final policy may move.

**Debugging order.** First verify data, templates, masks, and indexing with unit tests; then confirm that the reward model ranks held-out pairs well and is calibrated; then check that the initial KL is zero and that the PPO ratio is 1 on the first minibatch; then watch reward, KL, entropy, response length, clip fraction, and value explained variance; only then tune learning rate, $\beta$, and epochs. Read samples throughout: rising reward with degenerate text means reward hacking.

### Behaviour of RLHF-trained models

Because the reward arrives per sequence, PPO reinforces every token pattern that tends to accompany high-reward responses, including style, length, and phrases, not only the content that earned the reward. Sequence-level rewards can amplify style collapse: outputs become more uniform and less diverse than the SFT model's (mode-seeking under the reverse KL). Generating several responses per prompt and computing advantages relative to their mean reduces prompt-level noise and helps. RLHF improves helpfulness and harmlessness as judged by preference, but the reference model's knowledge bounds factuality: RLHF can make a model express uncertainty better, but it cannot add facts the model lacks, and optimizing for rater approval can reward confident fabrications that raters cannot check.

**Why on-policy learning is still worth it.** Unlike offline methods, PPO evaluates the current policy's own outputs, so the reward model's errors in the policy's actual distribution are exposed to optimization (which is the overoptimization risk) but also corrected by the KL and by fresh feedback in iterative pipelines. Each batch of trajectories is used for a few epochs and then discarded; responses cannot be replayed indefinitely because they become off-policy as the policy changes. RLHF with PPO can be viewed as approximate policy iteration on the KL-regularized objective: the KL-regularized Bellman backup adds a $-\beta\log\frac{\pi}{\pi_{\text{ref}}}$ term at every step, which keeps each improvement step conservative.

**Advantages and disadvantages.** PPO-based RLHF is general (any reward, including non-differentiable ones), on-policy (it optimizes the actual generated distribution), and was proven at scale (InstructGPT, ChatGPT-era models). It is expensive (four models, generation in the loop), complex (many interacting hyperparameters and failure modes), and exposed to reward hacking. These costs motivated direct preference optimization and simpler RL methods (Chapter 36), but PPO's framework of reward, KL regularization, and on-policy improvement remains the conceptual core of post-training.

## Objective accounting: masks, sampling, and KL gradients

### Sequence likelihood and the unit being averaged

For a prompt $x$ and response $y_{1:T}$, the response log-likelihood is $\sum_{t=1}^T\log\pi_\theta(y_t\mid x,y_{<t})$. The prompt supplies conditioning information, not supervised response targets unless the training objective explicitly includes it. Padding must not contribute to either the numerator or denominator of a token-mean loss. Shift logits and labels once, and verify the end-of-sequence convention. A loss that trains the model to predict each token from itself can be numerically low and semantically worthless.

Two common averages define different empirical objectives:

$$
L_{\mathrm{token}}=\frac{\sum_i\sum_{t=1}^{T_i}\ell_{it}}{\sum_iT_i},
\qquad
L_{\mathrm{sequence}}=\frac1B\sum_i\frac1{T_i}\sum_t\ell_{it}.
$$

The token mean gives longer responses proportionally more influence; the sequence mean gives each response equal total weight. Neither is universally correct. If a response is split into several chunks, the sequence-weighted objective can change even when the token multiset does not. With gradient accumulation or multiple devices, average weighted loss sums and counts so that unequal local token counts do not accidentally give every microbatch or rank equal weight. This is a property of the statistical objective, not just throughput accounting.

### An unbiased KL estimate can have the wrong autodiff gradient

Consider one fixed context and a finite action distribution $p_\theta$ compared with a frozen reference $q$, with common positive support. The forward KL is

$$
K(\theta)=\sum_ap_\theta(a)\log\frac{p_\theta(a)}{q(a)},\qquad
\nabla K=\mathbb{E}_{p_\theta}\left[
\nabla\log p_\theta(a)\log\frac{p_\theta(a)}{q(a)}\right].
$$

The omitted constant-one term has zero expectation because the score has mean zero. If an action is sampled and then treated as a fixed index by autodiff, differentiating only $\log(p_\theta(a)/q(a))$ gives the score itself, whose expectation is zero. The scalar estimator is unbiased for KL, while that naive gradient is not its full derivative: it ignores the derivative of the sampling distribution.

For $r=q/p_\theta$, $k_3=r-1-\log r$ is a nonnegative unbiased scalar estimator. Its derivative at a fixed sampled action is $(1-r)\nabla\log p_\theta(a)$. Averaging under the current policy gives

$$
\mathbb{E}_{p_\theta}[\nabla k_3]
=-\mathbb{E}_{q}[\nabla\log p_\theta(a)]
=\nabla\mathrm{KL}(q\Vert p_\theta).
$$

Thus the naive fixed-sample gradient corresponds to the opposite KL in this particular setup. A complete gradient of the expectation includes the score contribution as well as the derivative of the sampled function. If samples come from a frozen old policy, the optimized surrogate is different again; appropriate importance weights and detach conventions must be derived for that objective. Do not choose a KL implementation merely because its logged values match an exact scalar calculation.

In a score-function actor update, using a detached per-action reward penalty $-\beta\log(p/q)$ supplies the forward-KL score term at the sampling policy for the fixed-context objective. In sequential language generation, contexts are also policy-induced, so distinguish an exact trajectory objective from a tokenwise surrogate evaluated on collected contexts. A frozen reference, old-policy denominator, and current actor perform different mathematical jobs even when their tensors have identical shapes.

### Reward models identify differences, not an absolute scale

The Bradley–Terry probability $P(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$ is unchanged by adding any prompt-dependent constant to all rewards. That offset is not identified by comparisons. Multiplying reward differences by a positive constant changes preference probabilities unless the comparison-noise temperature is changed too. In policy optimization, multiplying rewards while keeping the KL coefficient fixed changes the reward-versus-divergence trade-off. "Normalize the rewards" therefore needs an exact definition of which moments, over which prompts and samples, with which frozen statistics.

A reward model with high pairwise accuracy may be poor at distinguishing candidates in the extreme region searched by best-of-n or RL. Report performance on policy-generated comparisons and on length-controlled or otherwise confound-controlled slices. If annotator disagreement is irreducible under the observed context, optimizing toward arbitrarily confident reward margins can overfit annotation noise. Calibration of comparison probabilities and ranking of outputs are related but different checks.

### Laboratory: scalar KL versus its gradient

```python
def posttraining_depth_checks():
    import numpy as np
    from scipy.special import softmax
    logits = np.array([0.3, -0.4, 0.8])
    q = np.array([0.2, 0.5, 0.3])
    p = softmax(logits)
    score = np.eye(3)-p[None, :]
    logratio = np.log(p/q)
    exact_grad = (p*logratio) @ score
    fixed_k1_grad = p @ score
    fixed_k3_grad = (p-q) @ score
    assert np.allclose(fixed_k1_grad, 0)
    assert not np.allclose(exact_grad, fixed_k1_grad)
    assert np.allclose(fixed_k3_grad, p-q)
    ratio = q/p
    assert np.isclose(p @ (ratio-1-np.log(ratio)), p @ logratio)
    step = 1e-6
    def forward_kl(z):
        v = softmax(z)
        return v @ np.log(v/q)
    finite_difference = np.array([
        (forward_kl(logits+step*e)-forward_kl(logits-step*e))/(2*step)
        for e in np.eye(3)])
    assert np.allclose(finite_difference, exact_grad, atol=1e-8)
    loss_sums = np.array([2., 18.])
    lengths = np.array([1, 9])
    assert np.isclose(loss_sums.sum()/lengths.sum(), 2)
    print("post-training depth: exact KL, fixed-index gradients, token weighting passed")
posttraining_depth_checks()
```

## Mechanisms in depth: imitation, adapters, preference likelihoods, and optimization pressure

This section derives the quantitative facts behind the practices described above: how errors compound under imitation, what LoRA's gradients are at initialization, what a Bradley–Terry reward model can and cannot identify, how label noise limits it, why optimizing a learned reward eventually stops improving true quality, where the best-of-$n$ KL formula comes from, how adaptive KL control behaves, and where the compute of an RLHF iteration goes. The code at the end of the section reproduces every number.

### Why imitation errors compound

SFT is behaviour cloning (Chapter 30): the model is trained on states (prefixes) produced by the demonstrator and deployed on states produced by itself. Ross and Bagnell (2010) made the consequence precise. Suppose the learner errs with probability $\epsilon$ at each step on states the demonstrator visits, and, in the worst case, once it has erred it is in states the training data never covered and keeps incurring cost until the episode ends. The probability of being off track at step $t$ is $1-(1-\epsilon)^t$, so the expected cost over a horizon $T$ is

$$
\sum_{t=1}^T\big(1-(1-\epsilon)^t\big)\ \le\ \sum_{t=1}^Tt\epsilon=\frac{\epsilon T(T+1)}{2},
$$

quadratic in $T$, whereas a learner that recovers after each error pays about $\epsilon T$. In the laboratory, with $\epsilon=0.01$ and $T=100$, the absorbing learner is off track for 37.2 of the 100 steps (simulation and closed form agree), against 1.0 for a learner that recovers; the linear bound $\epsilon T^2/2=50$ is loose here because $\epsilon T=1$ is not small. Ross and Bagnell's bound for behaviour cloning is $O(\epsilon T^2)$, and DAgger (Ross, Gordon, and Bagnell, 2011), which labels the learner's own states with the expert's actions, reduces it to $O(\epsilon T)$.

Two caveats keep this from being overstated for language models. The absorbing assumption is pessimistic: a language model that makes a small mistake can often continue sensibly, because the pretraining distribution covers a vast range of prefixes. And the quadratic bound concerns cost on states the demonstrations do not cover, which for chat models shows up as degeneration on long generations, repetition after an early error, and failure to recover from a wrong reasoning step. On-policy methods (RLHF, on-policy distillation, rejection-sampling fine-tuning on the model's own samples) train on the model's own prefixes, which is the language-model analogue of DAgger's remedy.

### LoRA's gradients and the reason for its initialization

For a LoRA layer $h=W_0x+\frac\alpha rBAx$ with upstream gradient $G=\partial\mathcal{L}/\partial h$ (one row per example, stacked over the batch), the chain rule gives

$$
\frac{\partial\mathcal{L}}{\partial B}=\frac\alpha rG^\top(XA^\top),\qquad\frac{\partial\mathcal{L}}{\partial A}=\frac\alpha r(GB)^\top X,
$$

where $X$ stacks the inputs. With $B=0$ at initialization, $\partial\mathcal{L}/\partial A=0$ and $\partial\mathcal{L}/\partial B\neq0$: the first step moves only $B$, in the directions spanned by the random projections $XA^\top$, after which both factors learn. The laboratory confirms both statements with autograd. Zero-initializing $A$ instead of $B$ is symmetric and also works; initializing both to zero makes both gradients zero forever, and initializing both randomly perturbs the pretrained function before training begins. The update $\Delta W=\frac\alpha rBA$ has rank at most $r$ at every step, but the subspace it occupies is learned, which is why small ranks suffice when the required change is concentrated in a few directions.

The original LoRA parameterization uses $\alpha/r$, but it does not guarantee learning-rate transfer across ranks; the initialization variance, optimizer, and whether $\alpha$ changes with $r$ all matter. Kalajdzievski (2023) analysed the limit of large rank and argued that the factor should scale as $\alpha/\sqrt r$ for learning to remain stable without collapsing gradients as $r$ grows (rsLoRA); with $\alpha/r$, large ranks learn more slowly than small ones under the same learning rate, which can make high-rank LoRA appear not to help.

### What a Bradley–Terry reward model identifies

The Bradley–Terry likelihood depends on rewards only through differences $r_i-r_j$ of compared responses. Collect the comparisons into a graph whose vertices are responses and whose edges join compared pairs. The negative log-likelihood is convex in the rewards, and its Hessian is a weighted graph Laplacian, $\sum_{(i,j)}\sigma(\Delta_{ij})\sigma(-\Delta_{ij})(e_i-e_j)(e_i-e_j)^\top$, whose null space is spanned by the indicator vectors of the connected components. Rewards are therefore identified up to one additive constant per connected component, not one constant overall: differences between responses that are never linked by any chain of comparisons are not determined by the data at all. In the laboratory, two groups of three responses compared only within groups give a Laplacian with two zero eigenvalues; maximum-likelihood fits from two initializations agree on within-group differences (0.991 against a true value of 1) and disagree arbitrarily across groups (0.83 and 5.83).

A neural reward model shares parameters across prompts, so its outputs are always defined, but cross-prompt comparisons of its scores rest on its inductive bias rather than on data, since annotators compare responses only within a prompt. Per-prompt or per-group normalization is one design choice, used in GRPO; it changes relative prompt weighting and is not required by every RLHF method. In particular, a reward model's absolute scores should not be used to rank prompts by difficulty or to compare answers to different questions without separate validation.

### Label noise limits accuracy and shrinks margins

If each label is flipped independently with probability $e<1/2$, a pair with true margin $\Delta$ is observed as a win with probability $e+(1-2e)\sigma(\Delta)$. Two consequences follow. A model that knows the true margins exactly reaches an expected accuracy of $e+(1-2e)\thinspace\mathbb{E}[\sigma(\vert\Delta\vert)]$ on the noisy labels, which is the ceiling against which reward-model accuracy should be judged; in the laboratory, margins drawn from a normal distribution with standard deviation 2 give a noise-free ceiling of 0.777 and a ceiling of 0.666 with $e=0.2$. And a Bradley–Terry fit to noisy labels learns compressed margins, because the logistic link cannot represent the floor and ceiling at $e$ and $1-e$: regressing noisy outcomes on the true margin gives a fitted slope of 0.418 instead of 1. The ranking of responses is preserved, so pairwise accuracy is unaffected, but the reward scale shrinks, which changes the effective value of the KL coefficient $\beta$ in RLHF and the implicit temperature in DPO. Repeated annotations per pair, gold questions to estimate annotator error rates, and noise-aware likelihoods that model $e$ explicitly address it.

### Why optimizing a learned reward stops improving true quality

Let a response have true reward $r$ and proxy reward $\hat r=r+\varepsilon$, with independent error $\varepsilon$, and select the best of $n$ samples by the proxy. If $r$ and $\varepsilon$ are centred Gaussian variables with variances $\sigma_r^2$ and $\sigma_\varepsilon^2$, the conditional expectation is linear, $\mathbb{E}[r\mid\hat r]=\rho\thinspace\hat r$ with reliability $\rho=\sigma_r^2/(\sigma_r^2+\sigma_\varepsilon^2)$, so the true gain of selection is exactly $\rho$ times the proxy gain at every $n$. In the laboratory with $\rho=0.5$, the ratio is 0.501 at $n=4$ and 0.494 at $n=64$. Under Gaussian errors, then, more optimization always helps the true reward, only at a discount.

Heavy-tailed errors change the picture. If occasional responses have very large positive errors, the maximum over many samples is eventually decided by the error rather than by the true reward, and the selected response's true reward returns toward the average. With Student-$t$ errors with 1.5 degrees of freedom (scale 0.5) and standard normal true rewards, the true reward of the selected response is $+0.73$ at $n=4$, peaks at $+0.93$ at $n=16$, and falls to $+0.25$ at $n=256$ and $+0.06$ at $n=4096$, while the proxy reward of the selected response keeps rising, to 171. This is the overoptimization curve of Gao, Schulman, and Hilton (2023) in its simplest form, and it shows that the decline needs no adversary: it is a property of selection under heavy-tailed proxy error. Kwa, Thomas, and Garriga-Alonso (2024) analyse the RLHF case and argue that a KL penalty alone does not prevent this failure when the reward error is heavy-tailed. Learned reward models plausibly have such tails on inputs far from their training data, such as degenerate text or exploits.

### Deriving the best-of-$n$ KL

Let the reward of a sample from the base policy $p$ have a continuous distribution with CDF $F$, and let $u=F(r(y))$, which is uniform on $[0,1]$ under $p$. The best of $n$ samples has the largest $u$, whose density is $nu^{n-1}$ (the probability that all $n$ fall below $u$ is $u^n$). The best-of-$n$ policy is therefore $\pi_n(y)=n\thinspace F(r(y))^{n-1}p(y)$, and

$$
\mathrm{KL}(\pi_n\Vert p)=\mathbb{E}_{\pi_n}\big[\log n+(n-1)\log u\big]=\log n+(n-1)\thinspace\mathbb{E}[\log u]=\log n-\frac{n-1}{n},
$$

because under $\pi_n$ the variable $u$ follows a $\mathrm{Beta}(n,1)$ distribution, for which $\mathbb{E}[\log u]=-1/n$. The laboratory checks $\mathbb{E}[\log u]$ by sampling ($-0.4987$ against $-0.5$ for $n=2$, $-0.0626$ against $-0.0625$ for $n=16$). With ties or discrete rewards the formula is an upper bound on the actual divergence (Beirami et al., 2024). Because the divergence grows only logarithmically in $n$, best-of-$n$ reaches moderate KL budgets cheaply, which is why it is a strong baseline at matched KL.

### Adaptive KL control and the reverse-KL penalty

Ziegler et al. (2019) adjust the coefficient to track a target divergence: with measured divergence $`\mathrm{KL}_t`$ and target $\mathrm{KL}^\star$, the error $`e_t=\mathrm{clip}\big((\mathrm{KL}_t-\mathrm{KL}^\star)/\mathrm{KL}^\star,-0.2,0.2\big)`$ updates $\beta_{t+1}=\beta_t(1+K_\beta e_t)$. This is a proportional controller acting on $\log\beta$, since $\log\beta_{t+1}\approx\log\beta_t+K_\beta e_t$, and the clipping limits the step when the error is large. In the laboratory, applied to the exact KL-regularized optimum of a 50-token problem whose divergence decreases with $\beta$, the controller starts at a KL of 4.21, moves slowly at first because each step is clipped (3.89 after 50 updates), and settles at the target of 1.0 with $\beta=1.14$. The controller makes the final divergence, not $\beta$, the hyperparameter, which is easier to compare across reward models whose scales differ (see the label-noise discussion above).

The penalty is not an entropy bonus. For any policy $\pi$ and reference $\pi_{\text{ref}}$,

$$
\mathrm{KL}(\pi\Vert\pi_{\text{ref}})=-\sum_y\pi(y)\log\pi_{\text{ref}}(y)-H(\pi),
$$

the cross-entropy to the reference minus the policy's entropy (the laboratory checks $1.0569=4.3462-3.2892$). The entropy term discourages collapse to a single response, as an entropy bonus would, but the cross-entropy term additionally keeps the policy on responses the reference finds likely. An entropy bonus alone would reward spreading probability over text the reference considers implausible, which is how pure entropy regularization can degrade fluency.

### Where the compute of an RLHF iteration goes

Count FLOPs per response token with $N$ parameters per model, $2N$ for a forward pass and $6N$ for a forward and backward pass (Chapter 40). Generation by the policy costs $2N$; scoring by the reference and the reward model $2N$ each; old log-probabilities and values $4N$; and $E$ epochs of policy and critic training $6NE$ each. For $E=2$ the training passes account for 71% of the FLOPs and generation for only 6%. Measured wall-clock time typically shows the opposite: generation is decoding, which is memory-bandwidth-bound at a small fraction of peak throughput (Chapter 44), so the 6% of FLOPs can take most of the time. This difference between FLOP share and time share is why RLHF systems run generation on a separate inference engine with its own parallelism and batching, synchronize weights to it after each update, and overlap generation of the next batch with training on the current one, at the cost of a one-step policy lag that the importance ratio must absorb (Chapter 36).

```python
# Checks for the derivations of this section.
import numpy as np, torch
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Compounding errors in imitation: an absorbing off-track state gives cost sum_t (1 - (1 - eps)^t), about eps T^2 / 2.
eps, T = 0.01, 100
exact = sum(1 - (1 - eps) ** t for t in range(1, T + 1))
off = np.zeros(200000, bool); cost = 0.0
for t in range(T):
    off |= rng.random(off.size) < eps; cost += off.mean()
print(f"1. off-track steps per episode: simulated {cost:.2f}, exact {exact:.2f}, eps T^2/2 = {eps * T * T / 2:.1f}, recoverable learner eps T = {eps * T:.1f}")

# 2. LoRA gradients at initialization: dL/dA = 0 because B = 0, dL/dB = (alpha/r) G (A x)^T.
d, k, r, alpha = 16, 12, 4, 8
W0 = torch.randn(d, k); A = (torch.randn(r, k) / k ** 0.5).requires_grad_(); B = torch.zeros(d, r, requires_grad=True)
x = torch.randn(32, k); target = torch.randn(32, d)
h = x @ W0.T + (alpha / r) * (x @ A.T) @ B.T; loss = ((h - target) ** 2).sum() / 2; loss.backward()
G = (h - target).detach()
print("2. |dA| =", A.grad.abs().max().item(), " dB matches formula:", torch.allclose(B.grad, (alpha / r) * G.T @ (x @ A.T).detach(), atol=1e-5))

# 3. Bradley-Terry identifies reward differences only within connected components of the comparison graph.
items = 6; true_r = torch.tensor([0., 1., 2., 0., -1., 1.5]); comp = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]   # two components
pairs = []
for i, j in comp:
    for _ in range(4000):
        w = rng.random() < torch.sigmoid(true_r[i] - true_r[j]).item(); pairs.append((i, j) if w else (j, i))
P = torch.tensor(pairs)
def fit(init):
    rr = init.clone().requires_grad_(); opt = torch.optim.LBFGS([rr], max_iter=200, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l = -torch.nn.functional.logsigmoid(rr[P[:, 0]] - rr[P[:, 1]]).mean(); l.backward(); return l
    opt.step(closure); return rr.detach()
r1, r2 = fit(torch.zeros(items)), fit(torch.tensor([0., 0., 0., 5., 5., 5.]))
print("3. within-component differences (fit 1, fit 2):", (r1[1] - r1[0]).item().__round__(3), (r2[1] - r2[0]).item().__round__(3),
      " cross-component difference r3 - r0:", (r1[3] - r1[0]).item().__round__(3), (r2[3] - r2[0]).item().__round__(3))
Lap = torch.zeros(items, items)
for i, j in comp: Lap[i, i] += 1; Lap[j, j] += 1; Lap[i, j] -= 1; Lap[j, i] -= 1
print("3b. zero eigenvalues of the comparison-graph Laplacian:", int((torch.linalg.eigvalsh(Lap).abs() < 1e-6).sum()))

# 4. Label flips with probability e: P(observed win) = e + (1 - 2e) sigma(D). A BT fit on noisy labels shrinks margins.
e = 0.2; D = torch.tensor(rng.normal(0, 2, 200000), dtype=torch.float32); win = torch.rand(D.shape) < torch.sigmoid(D)
flip = torch.rand(D.shape) < e; obs = (win ^ flip).float()
slope = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([slope], max_iter=100, line_search_fn='strong_wolfe')
def cl():
    opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(slope * D, obs); l.backward(); return l
opt.step(cl)
print(f"4. BT slope fitted on labels flipped with prob {e}: {slope.item():.3f} (1 without noise); best achievable accuracy {(torch.sigmoid(D.abs()).mean() * (1 - 2 * e) + e).item():.3f} vs {torch.sigmoid(D.abs()).mean().item():.3f} noise-free")

# 5. Optimizer's curse. Gaussian errors: true gain / proxy gain = reliability. Heavy-tailed errors: true gain of best-of-n eventually falls.
def bon(n, noise, trials=4000):
    rt = rng.standard_normal((trials, n)); est = rt + noise((trials, n)); idx = est.argmax(1)
    return rt[np.arange(trials), idx].mean(), est[np.arange(trials), idx].mean()
for n in (4, 64):
    t_g, p_g = bon(n, lambda s: rng.standard_normal(s))
    print(f"5. Gaussian, n={n:3d}: true gain {t_g:.3f}, proxy gain {p_g:.3f}, ratio {t_g / p_g:.3f} (reliability 0.5)")
for n in (1, 4, 16, 64, 256, 1024, 4096):
    t_h, p_h = bon(n, lambda s: 0.5 * rng.standard_t(1.5, s), trials=2000)
    print(f"5b. Student-t(1.5) error, n={n:5d}: true reward of selected {t_h:+.3f}, proxy {p_h:8.2f}")

# Autograd and graph-identifiability assertions supplement the printed examples.
assert (torch.linalg.eigvalsh(Lap).abs() < 1e-6).sum().item() == 2

# 6. The best-of-n distribution of the reward CDF value is Beta(n, 1): E[log F] = -1/n, so KL = log n - (n - 1)/n.
for n in (2, 16): u = rng.random((200000, n)).max(1); print(f"6. n={n}: E[log F] {np.log(u).mean():.4f} vs {-1 / n:.4f}; KL {np.log(n) + (n - 1) * np.log(u).mean():.4f} vs {np.log(n) - (n - 1) / n:.4f}")

# 7. Adaptive KL control (Ziegler et al.): beta <- beta (1 + K_beta clip((KL - target)/target, -0.2, 0.2)) on an exact KL-regularized optimum.
V = 50; logref = torch.log_softmax(torch.randn(V), 0); rew = torch.randn(V) * 2
def kl_at(beta):
    lp = torch.log_softmax(logref + rew / beta, 0); return (lp.exp() * (lp - logref)).sum().item()
beta, target, Kb = 0.05, 1.0, 0.1; hist = []
for step in range(300):
    kl = kl_at(beta); beta *= 1 + Kb * np.clip((kl - target) / target, -0.2, 0.2); hist.append((kl, beta))
print(f"7. adaptive KL: initial KL {hist[0][0]:.2f}, KL after 50 / 300 updates {hist[49][0]:.3f} / {hist[-1][0]:.4f} (target {target}), final beta {hist[-1][1]:.3f}")

# 8. KL to the reference = cross-entropy to the reference minus entropy: an entropy bonus is not a reference KL.
p = torch.softmax(torch.randn(V), 0); q = logref.exp()
print(f"8. KL(p||ref) {(p * (p.log() - q.log())).sum():.4f} = CE(p, ref) {-(p * q.log()).sum():.4f} - H(p) {-(p * p.log()).sum():.4f}")

# 9. FLOPs of one PPO-RLHF iteration per response token, with N parameters per model, 2N per forward, 6N per forward+backward.
N = 7e9; E = 2   # PPO epochs over the batch
flops = {"generation (policy)": 2 * N, "reference scoring": 2 * N, "reward scoring": 2 * N, "old log-probs and values": 4 * N,
         "policy training": 6 * N * E, "critic training": 6 * N * E}
tot = sum(flops.values())
print("9. share of FLOPs per response token:", {k: round(v / tot, 3) for k, v in flops.items()})
```

## Constitutional AI and model merging

Two post-training topics come up often in interviews at labs that train assistants: training on AI feedback guided by written principles, and combining fine-tuned models by operating directly on their weights. This section describes the Constitutional AI pipeline and its failure modes, and derives when weight averaging works.

### The Constitutional AI pipeline

Constitutional AI (Bai et al., 2022) trains a harmless and helpful assistant with little human labelling of harmfulness, replacing it with a list of natural-language principles. It has two stages. In the supervised stage, a helpful model responds to prompts designed to elicit harmful answers; the same model is then asked to critique its response according to a randomly drawn principle and to revise it, possibly over several rounds; the model is fine-tuned on the revised responses. In the reinforcement-learning stage, the fine-tuned model generates pairs of responses, and a feedback model is asked which response better satisfies a principle; its normalized preference probabilities become soft labels for a preference model, which then serves as the reward for RL as in RLHF. Because the labels come from a model, this stage is reinforcement learning from AI feedback (RLAIF).

Several design choices matter and are typical interview follow-ups. Asking the feedback model to reason step by step before choosing improves agreement with human judgments, and its probabilities are often overconfident, so they are clamped or calibrated before training. Sampling principles at random over many comparisons averages over the idiosyncrasies of any single phrasing. The paper's goal was harmlessness without evasiveness: a model that explains why it will not help with a harmful request, rather than refusing with no explanation or refusing benign requests. Later work found that RLAIF can match RLHF on some tasks, such as summarization, when the labelling model is strong (Lee et al., 2023).

The known limitations are those of any learned judge. The feedback model may prefer its own style or longer answers, which the policy can then exploit; the principles encode choices that must be made explicitly and audited; and AI feedback cannot exceed the judge's competence on tasks the judge cannot evaluate, which connects to scalable oversight (Chapter 59). Evaluation therefore still needs human-labelled test sets, including adversarial prompts and benign prompts that resemble harmful ones, so that both harmful compliance and over-refusal are measured.

### Why averaging weights can work

Averaging the weights of two networks is meaningless in general, because hidden units have no fixed order. Permuting the hidden units of a one-hidden-layer network, together with the corresponding rows of the first matrix and columns of the second, leaves the function unchanged, yet averaging a network with its own permuted copy produces a different function, usually a much worse one. The executable check demonstrates this: the permuted network computes exactly the same outputs, while the average of the two weight sets does not.

Averaging works when the models lie in a common region of weight space where the loss is approximately convex, which is the case for models fine-tuned from the same pretrained initialization. Such models are often *linearly mode connected*: the loss along the straight line between them stays low. In that region a first-order argument applies. If $\theta_1$ and $\theta_2$ are close and the loss is approximately quadratic with minimum region spanning both, the loss at their average is no larger than the average of their losses, by convexity, and often lower, because averaging cancels some of each run's idiosyncratic noise, much as an ensemble does but at the cost of a single model.

Model soups (Wortsman et al., 2022) average models fine-tuned from one initialization with different hyperparameters; a greedy soup adds each model only if it improves held-out accuracy, which guards against including a model from a different basin. Stochastic weight averaging, exponential moving averages of weights during training, and checkpoint averaging rest on the same principle along one training trajectory.

### Task vectors, interference and TIES

A task vector is the change produced by fine-tuning, $\tau=\theta_{\text{ft}}-\theta_{\text{pre}}$. Task arithmetic (Ilharco et al., 2023) adds scaled task vectors to the pretrained weights to combine skills, $\theta=\theta_{\text{pre}}+\lambda\sum_k\tau_k$, and subtracts a task vector to remove a behaviour. In a linearized model, where outputs depend linearly on weights near $\theta_{\text{pre}}$, the effects of task vectors add exactly; the method works to the extent that fine-tuning stays in this approximately linear regime and that different tasks change different parameters.

Interference arises when task vectors conflict. TIES-merging (Yadav et al., 2023) reduces it in three steps: trim each task vector to its largest-magnitude entries, since small changes are mostly noise; elect a sign for each parameter by the sign of the summed trimmed values; and average only the entries that agree with the elected sign. For two task vectors $(0.5,-0.4,0.01)$ and $(0.3,0.6,-0.02)$, trimming the smallest entry of each and electing signs gives the merged change $(0.4,0.6,0)$ before scaling: the first coordinate averages two agreeing updates, the second keeps the larger update whose sign wins, and the noisy third coordinate is dropped. A simple sum would instead give $(0.8,0.2,-0.01)$, where the second task's large change has been mostly cancelled. Merging is cheap and requires no training data, but it is not guaranteed to preserve every skill, and merged models should be evaluated on each component task.

### A worked question: combining a code model and a chat model

An interviewer asks whether a team can merge a code-specialized fine-tune and a chat fine-tune of the same base model instead of training a combined model. The first check is shared initialization: both must be fine-tuned from the same base checkpoint, or the weights are not aligned. Next, measure the loss along the interpolation path between the two models on both code and chat evaluations; a low barrier suggests that averaging or task arithmetic will work. Then compare simple averaging, task arithmetic with a tuned scale, and TIES on held-out code and chat benchmarks, including safety and refusal evaluations, since a merge can silently undo safety fine-tuning present in only one model. If merged models lose too much, multi-task fine-tuning on a mixture of both datasets is the reliable alternative. The answer should mention the tokenizer and chat template, which must be identical, and the evaluation of each capability separately rather than only an average score.

### Executable merging checks

```python
# Merging checks: permutation symmetry, convexity of averaging in a basin, TIES example.
def merging_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    W1, W2 = rng.normal(size=(16, 4)), rng.normal(size=(1, 16))
    f = lambda A, B, x: B @ np.maximum(A @ x, 0)
    perm = rng.permutation(16)
    P1, P2 = W1[perm], W2[:, perm]
    x = rng.normal(size=(4, 200))
    assert np.allclose(f(W1, W2, x), f(P1, P2, x))
    avg = f((W1 + P1) / 2, (W2 + P2) / 2, x)
    assert np.abs(avg - f(W1, W2, x)).mean() > .3
    H = np.diag([3., 1., .5])
    loss = lambda t: .5 * t @ H @ t
    t1, t2 = rng.normal(scale=.3, size=3), rng.normal(scale=.3, size=3)
    assert loss((t1 + t2) / 2) <= (loss(t1) + loss(t2)) / 2
    tau1, tau2 = np.array([.5, -.4, .01]), np.array([.3, .6, -.02])
    def trim(t, k=2):
        keep = np.argsort(-np.abs(t))[:k]; out = np.zeros_like(t); out[keep] = t[keep]; return out
    T = np.stack([trim(tau1), trim(tau2)])
    sign = np.sign(T.sum(0))
    agree = (np.sign(T) == sign) & (T != 0)
    merged = np.where(agree.any(0), (T * agree).sum(0) / np.maximum(agree.sum(0), 1), 0)
    assert np.allclose(merged, [.4, .6, 0]) and np.allclose(tau1 + tau2, [.8, .2, -.01])
    print('Merging: permuted-average error', np.abs(avg - f(W1, W2, x)).mean(), 'TIES merge', merged)
merging_checks()
```

The permutation and TIES checks are exact. The convexity check illustrates the quadratic-basin argument on one random pair; it does not show that real fine-tuned models lie in such a basin, which must be measured.

## Forgetting as a divergence question: why on-policy updates move less

The section on forgetting listed mitigations. A sharper account explains *why* some fine-tuning methods forget more than others at the same gain on the new task, and it rests on one quantity: the KL divergence between the fine-tuned and the base policy, measured on the new task's inputs.

**The minimum-divergence solution.** Fix a prompt distribution and a set $C$ of acceptable responses (a correct answer, a satisfied rubric), with base success $s_0=\pi_0(C)$. Among all policies with success at least $c>s_0$, the one closest to the base in $\mathrm{KL}(\pi\Vert\pi_0)$ is the **information projection**: it rescales the base within $C$ and within its complement,

$$
\pi^\star(y)=\pi_0(y)\cdot\begin{cases}c/s_0,&y\in C,\\(1-c)/(1-s_0),&y\notin C,\end{cases}\qquad\mathrm{KL}(\pi^\star\Vert\pi_0)=c\log\frac c{s_0}+(1-c)\log\frac{1-c}{1-s_0}.
$$

*Proof.* For any $\pi$ with $\pi(C)=c$, the chain rule of KL splits $\mathrm{KL}(\pi\Vert\pi_0)$ into the divergence between the two-point distributions $(c,1-c)$ and $(s_0,1-s_0)$ plus the average divergence of the conditional distributions inside $C$ and outside it. The first term is fixed by $c$; the second is zero exactly when the conditionals equal the base's, which is $\pi^\star$. Larger $c$ only increases the first term, so the constraint is active. This is the same exponential-tilt structure as the KL-regularised optimum of the RLHF section above, with a reward that is the indicator of $C$.

**What each method converges to.** SFT on demonstrations minimises $\mathrm{KL}(p_{\mathrm{demo}}\Vert\pi)$, so it moves the policy toward the *demonstrator's* distribution, whatever its distance from the base: if the demonstrations solve the task in a way the base rarely uses, SFT must travel far. On-policy policy gradient changes the logits in proportion to $\pi(y)(r(y)-\bar r)$: it raises responses the policy already produces in proportion to how often it produces them, so among the many policies that solve the task it drifts toward those that preserve the base's relative preferences, close to the information projection. Shenfeld, Pari and Agrawal (2025) call this RL's razor. They report that, across LLM and robotics experiments, the amount of forgetting of prior capabilities was predicted by the KL between fine-tuned and base policy *on the new task*, that on-policy RL reached the same new-task performance with smaller KL than SFT, and they give a theoretical argument for the bias of on-policy updates; Chu et al. (2025) report the related finding that outcome-reward RL generalised to rule and visual variants of their tasks where SFT memorised, while SFT remained needed to stabilise the output format before RL.

The laboratory makes the argument exact on a categorical policy over 50 responses, of which ten are correct; the base gives the correct set probability 0.492, mostly through five likely responses, and the demonstrations use the five rare correct ones. Training to a success rate of 0.9, SFT ends at a KL of 2.912 nats from the base, the exact policy gradient at 0.407, and the information projection, the minimum possible, is 0.381. Two caveats bound the claim. The argument concerns the divergence on the new task's inputs; forgetting on unrelated inputs depends on how the parameters that produce the change are shared, which a categorical model does not have. And SFT on *self-generated* filtered samples (rejection sampling) inherits much of RL's property, because its targets come from the policy's own distribution.

## LoRA beyond the basics: learning rates, decomposition and capacity

**LoRA+: the two factors need different learning rates.** Hayou, Ghosh and Yu (2024) analysed LoRA in the limit of large width $n$. Take the scalar model $f(x)=b\thinspace(a^\top x)$ with $x\in\mathbb R^n$, $a$ initialised with variance $1/n$ (so $a^\top x=\Theta(1)$) and $b=0$, the LoRA initialisation. With Adam-like updates, every coordinate moves by about the learning rate in magnitude, so after a step the feature changes by

$$
\Delta(a^\top x)=\sum_{i=1}^n\Delta a_i\thinspace x_i\approx\eta_a\sum_i|x_i|=\Theta(\eta_an),
$$

because the update direction aligns with $x$, while the change of $b$ is $\Theta(\eta_b)$. For the feature learned through $A$ to change by $\Theta(1)$ (neither exploding nor vanishing as $n$ grows) one needs $\eta_a=\Theta(1/n)$; for $B$ to move by $\Theta(1)$ one needs $\eta_b=\Theta(1)$. A single learning rate cannot do both: it either makes the $A$-path explode with width or leaves $B$ learning too slowly. The prescription is $\eta_B/\eta_A=\Theta(n)$. In the laboratory, two sign-gradient steps with equal rates of 0.01 change the feature $a^\top x$ by 1.91, 8.06 and 32.50 at widths 256, 1,024 and 4,096, growing linearly; with $\eta_a=1/n$ the change is 0.747, 0.787 and 0.793, stable across width. In practice the paper treats the ratio $\lambda=\eta_B/\eta_A$ as a hyperparameter and reports that good values are model- and task-dependent (around $2^4$ for RoBERTa under one initialisation and $2^1$–$2^2$ for Llama), with up to about twofold faster fine-tuning and 1–2 percent accuracy gains at the same cost. The same width-scaling logic underlies μP (Chapter 13).

**DoRA.** Liu et al. (2024) decompose each pretrained weight matrix into a magnitude vector (the column norms) and a direction (the column-normalised matrix), $W=m\odot\frac{V}{\Vert V\Vert_c}$, train the magnitude directly and apply LoRA to the direction, $V=W_0+BA$. Their weight-decomposition analysis found that full fine-tuning and LoRA move magnitude and direction in different patterns, and DoRA is designed to let them change independently; it merges into a single matrix after training, so inference cost is unchanged, and it reported consistent gains over LoRA at equal rank on commonsense, visual-instruction and other benchmarks.

**How much capacity does fine-tuning need?** A useful bound comes from information. An SFT example supplies up to $\log_2V$ bits per target token; an episode of outcome-reward RL supplies at most about one bit per sampled response for a binary reward (less when the outcome is predictable), however long the response. This suggests that RL fine-tuning needs far less adapter capacity than SFT on large datasets, so low-rank adapters should match full fine-tuning more easily in RL. Biderman et al. (2024) found the complementary result for SFT and continued pretraining: LoRA learns less and forgets less than full fine-tuning on code and mathematics, with the gap largest when much new information must be absorbed. The information argument is a bound and a heuristic, not a measured rank requirement.

## Distillation: forward KL, reverse KL and on-policy distillation

Distilling a teacher $t$ into a smaller student $s$ is a choice of divergence. **Word-level (forward-KL) distillation** minimises $\mathbb E_{x\sim\text{data}}\sum_t\mathrm{KL}(t(\cdot\mid x_{<t})\Vert s(\cdot\mid x_{<t}))$ on teacher-forced prefixes; its population optimum within a restricted family is **mode-covering**: the student spreads mass to cover every region where the teacher has mass, because missing teacher mass costs $\log(t/s)\to\infty$. **Sequence-level distillation** fine-tunes the student on teacher samples, which is forward KL at the sequence level. **Reverse KL**, $\mathrm{KL}(s\Vert t)$, is **mode-seeking**: putting student mass where the teacher has little is expensive, but ignoring a teacher mode costs nothing, so a small student concentrates on what it can represent well. For generation, reverse KL is usually preferable, because a student that covers all teacher modes poorly produces samples between modes that the teacher would never produce.

Reverse KL must be estimated on the student's own samples, which makes it a reinforcement-learning problem. Its gradient is

$$
\nabla\mathrm{KL}(s_\theta\Vert t)=\mathbb E_{y\sim s_\theta}\Big[\Big(\log\frac{s_\theta(y)}{t(y)}\Big)\nabla\log s_\theta(y)\Big],
$$

because the term $\mathbb E_{s}[\nabla\log s]$ is zero. For a sequence, $\log\frac{s(y)}{t(y)}$ is a sum of per-token log ratios, so **on-policy distillation** is policy gradient with a dense per-token reward $-\log\frac{s(y_k\mid y_{<k})}{t(y_k\mid y_{<k})}$, computed by one teacher forward pass over the student's sample. Generalised knowledge distillation (Agarwal et al., 2024) trains on the student's own sequences with token-level divergences from the teacher (including reverse KL and interpolations), and MiniLLM (Gu et al., 2024) optimises the reverse KL with policy-gradient techniques. Compared with RL from an outcome reward, the per-token signal carries far more information per episode, which is why on-policy distillation is cheap when a strong teacher exists. The same exposure-bias argument of the imitation section applies: training on the student's own prefixes corrects the train–test mismatch of teacher forcing.

The laboratory distils a bimodal teacher (two Gaussian modes at $\pm2.5$ with standard deviation 0.6, on a grid) into a single Gaussian. The forward-KL optimum sits between the modes (mean $+0.00$, standard deviation 2.86), and its samples have average teacher log-probability $-8.24$; the reverse-KL optimum picks one mode (mean $+2.50$, standard deviation 0.60), with teacher log-probability $-5.51$. The score-function gradient above agrees with a finite-difference derivative of the reverse KL to five decimals ($-1.93480$).

## Plackett–Luce and the statistics of reward learning

**Ranking more than two responses.** When annotators rank $K$ responses, the Plackett–Luce model generalises Bradley–Terry: the probability of the ordering $y_{(1)}\succ\cdots\succ y_{(K)}$ is the product of successive softmax choices,

$$
P(\text{ordering})=\prod_{i=1}^{K}\frac{e^{r(y_{(i)})}}{\sum_{j\ge i}e^{r(y_{(j)})}},
$$

the probability that the first-ranked item is chosen from all $K$, the second from the remaining $K-1$, and so on. For $K=2$ it is Bradley–Terry. Zhu, Jiao and Jordan (2023) show that both the full Plackett–Luce MLE and the simpler estimator that splits a ranking into all its pairs are consistent for a linear reward, and that the full MLE is asymptotically more efficient; splitting into pairs is convenient but treats dependent comparisons as independent.

**Coverage and pessimism.** The same paper analyses what happens when the learned reward is used to choose a policy. With a linear reward $r(y)=\theta^\top\phi(y)$ and comparison data whose feature differences have covariance $\Sigma_D=\frac1N\sum_n(\phi(y_n)-\phi(y_n'))(\phi(y_n)-\phi(y_n'))^\top$, the MLE satisfies, with high probability, a bound of the form $\Vert\hat\theta-\theta\Vert_{\Sigma_D+\lambda I}\lesssim\sqrt{(d+\log(1/\delta))/N}$: the reward is accurate in directions the comparisons explore and uncertain in directions they do not. A policy that maximises $\hat r$ is drawn to exactly those uncertain directions, because an overestimate there looks like high reward; this is the statistical root of reward hacking, the optimiser's curse of the overoptimization section in a different form. The authors show that greedy optimisation of the MLE reward can fail, while a **pessimistic** policy that maximises a lower confidence bound,

$$
\hat\pi=\arg\max_\pi\Big[\hat\theta^\top\mathbb E_\pi\phi-\beta\thinspace\Vert\mathbb E_\pi\phi-v\Vert_{(\Sigma_D+\lambda I)^{-1}}\Big]
$$

for a reference feature vector $v$, achieves near-optimal reward under a coverage assumption on the comparison data. The KL penalty of RLHF is a softer relative of the same idea: it keeps the policy where the data are.

The laboratory has four responses with linear rewards 1.00, 0.80, 1.08 and 0.70; the last is compared only three times among about 200 comparisons. Over 400 simulated datasets, the greedy MLE policy picks the rarely compared response in 44 percent of them and has an average regret of 0.186; the pessimistic policy, penalising the confidence width, has regret 0.133.

## Generative, rubric and ensemble rewards

**Generative reward models.** A Bradley–Terry reward model replaces the language-model head with a scalar and so discards the model's ability to reason in text. Generative verifiers (Zhang et al., 2024) instead train the model to *write* a verification, possibly with chain-of-thought, ending in a token such as "Yes" or "No", and use the probability of "Yes" as the score; training is ordinary next-token prediction on verification rationales, jointly with solution generation, and several sampled verifications can be averaged at test time (majority voting over rationales). They report large gains over discriminative verifiers in best-of-$N$ selection, for example from 73 to 93.4 percent on GSM8K. Generative reward models (Mahan et al., 2024) apply the same idea to preference judgements. The cost is inference compute per scored response.

**Rubrics as rewards.** In domains without a checkable answer, a judge can still check *criteria*. Rubrics as Rewards (Gunjal et al., 2025) writes an instance-specific rubric per prompt, a list of weighted criteria such as "mentions the contraindication", and computes the reward either as a weighted sum of per-criterion judge verdicts, $R=\sum_kw_k\mathbf 1[\text{criterion }k\text{ met}]/\sum_kw_k$, or by giving the judge the whole rubric. The paper reports relative improvements of up to 31 percent on HealthBench over judges that give a single Likert score, and lower variance across judge sizes. Rubric rewards are only as good as the rubric: criteria that can be satisfied superficially ("mentions X") invite the same exploitation as any proxy.

**Ensembles and weight averaging: what they can and cannot remove.** Ensembling reward models attacks the variance part of reward error. Write each member's score as $\hat r_m=r+e_{\mathrm{shared}}+e_m$, with an error component common to all members (from shared training data, shared pretraining, shared labelling biases) and an independent one. The ensemble mean averages away $e_m$ but leaves $e_{\mathrm{shared}}$ untouched, so the optimiser's curse continues to act on the shared part. Eisenstein et al. (2023) found exactly this pattern empirically: reward models that agree in distribution diverge under the shift induced by optimisation (they are underspecified), ensembles mitigate overoptimization, ensembles whose members differ in their *pretraining* seed help more than those that differ only in fine-tuning seed, and no ensemble eliminates reward hacking, because members share error patterns. WARM (Ramé et al., 2024) averages the *weights* of reward models fine-tuned from one initialisation, using the linear-mode-connectivity argument of the model-merging section; it costs one model at inference and reports a 79.4 percent win rate of the policy trained with it against one trained with a single reward model.

The laboratory selects the best of $n$ responses under heavy-tailed errors (Student-$t$ with 1.5 degrees of freedom) split into a shared and an independent part of equal scale. The true reward of the selected response is $+0.555$, $+0.634$, $+0.360$ and $+0.137$ for $n=4$, 16, 64 and 256 with a single reward model, and $+0.643$, $+0.747$, $+0.474$ and $+0.193$ with the mean of eight members that share the error: better at every $n$, but still falling with more optimisation. A hypothetical ensemble with no shared error does much better ($+1.267$ at $n=16$) and still declines at large $n$, because the mean of eight heavy-tailed errors is still heavy-tailed.

## Policy-gradient estimators for language models

Chapter 29 derives the policy-gradient theorem; three facts specific to language models decide which estimator to use. First, the reward is per sequence and the horizon is the response length, so with $\gamma=\lambda=1$ in GAE the advantage of every token is the final reward minus the critic's value at that token, and a learned critic is only useful if it predicts the outcome from partial responses better than a per-prompt average does. Second, most reward variance is *between prompts* (some prompts are easy for every response), so a baseline must depend on the prompt. Third, sampling several responses per prompt is cheap relative to training a critic of the policy's size.

These facts favour sample-based baselines. REINFORCE with a constant baseline is unbiased but leaves the prompt-level variance in place. The leave-one-out baseline of RLOO (Ahmadian et al., 2024), $b_i=\frac1{G-1}\sum_{j\ne i}R_j$ over $G$ responses to the same prompt, is independent of response $i$, so the estimator stays unbiased, and it removes the prompt's offset exactly. ReMax uses the reward of the greedy response as the baseline. GRPO (Chapter 36) uses the group mean, which differs from leave-one-out by the factor $G/(G-1)$, and divides by the group standard deviation. Ahmadian et al. report that REINFORCE-style estimators with such baselines outperformed PPO in their RLHF experiments at lower cost, because PPO's clipping and critic address variance problems that are small when each update is close to on-policy.

The laboratory compares the three unbiased estimators on 200 prompts with reward offsets uniform on $[-3,3]$ and four responses per prompt. The mean squared error of the estimated logit gradient for a sampled prompt is 0.57 without a baseline, 0.56 with the best *constant* baseline (it cannot remove per-prompt offsets) and 0.18 with leave-one-out.

## Recipes and research state, 2024–2026

Open post-training recipes converged on three stages. Tülu 3 (Lambert et al., 2024) documents one in full: SFT on a curated mixture, DPO on preference pairs that include on-policy responses, and **reinforcement learning with verifiable rewards** (RLVR) on tasks whose answers can be checked (mathematics, precise instruction following), with explicit decontamination of training data against the evaluation suite and a split between development and unseen evaluations. The trend through 2025 was to extend the verifiable-reward stage: rubric rewards and generative judges for domains without checkers, on-policy distillation from stronger models, and long reasoning traces (Chapter 36). Constitutional AI's idea of training from written principles was extended by **deliberative alignment** (Guan et al., 2024), which teaches a reasoning model the text of the safety specification and trains it to recall and reason over the relevant policy in its chain of thought before answering; the authors report that this improved jailbreak robustness while reducing over-refusal for OpenAI's o-series models. Open questions include how far RL-based post-training generalises beyond the reward's domain, how to keep learned and rubric rewards robust under long optimisation, and how to measure forgetting on capabilities nobody thought to evaluate.

### Laboratory: forgetting, LoRA+ scaling, distillation, pessimism, ensembles and baselines

The block below checks the claims of the preceding sections: the KL to the base of SFT, policy gradient and the information projection at matched success; the width scaling of the feature update under equal and LoRA+ learning rates; forward- and reverse-KL distillation of a bimodal teacher with the on-policy gradient against finite differences; greedy against pessimistic policies under uneven comparison coverage; best-of-$n$ selection with shared and independent reward errors; and the error of policy-gradient estimators with three baselines. Every number quoted in those sections is printed here. Each check uses its own seed; the block runs in about five seconds on a CPU.

```python
# Chapter 35 theory checks: on-policy RL versus SFT at matched success (KL to the base model), LoRA+
# learning-rate scaling with width, forward versus reverse KL distillation, pessimistic reward learning
# under poor coverage, reward ensembles with shared errors, and the variance of policy-gradient baselines.
import math
import numpy as np


def p35_softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def p35_kl(p, q):
    m = p > 0; return float(np.sum(p[m] * np.log(p[m] / q[m])))


def p35_razor(K=50, target=0.9, lr=0.5):
    z0 = np.zeros(K); z0[:5] = 2.0; z0[5:10] = -1.0         # base: responses 0-9 correct; 0-4 likely, 5-9 rare
    correct = np.zeros(K); correct[:10] = 1.0
    base = p35_softmax(z0)
    demo = np.zeros(K); demo[5:10] = 0.2                      # demonstrations use the rare correct responses
    def run(step):
        z = z0.copy()
        for _ in range(20000):
            p = p35_softmax(z)
            if p @ correct >= target: return p
            z += lr * step(p)
    sft = run(lambda p: demo - p)                             # gradient of the expected log-likelihood of demos
    rl = run(lambda p: p * (correct - p @ correct))           # exact policy gradient of the expected reward
    s0 = base @ correct                                       # minimum-KL policy with success >= target:
    tilt = base * np.where(correct > 0, target / s0, (1 - target) / (1 - s0))   # rescale the two groups
    return base @ correct, p35_kl(sft, base), p35_kl(rl, base), p35_kl(tilt, base)


def p35_lora_plus(widths=(256, 1024, 4096), seed=351):
    g = np.random.default_rng(seed); rows = []
    for n in widths:                                          # f(x) = b (a . x), x in R^n, a ~ N(0, 1/n), b = 0
        x = g.normal(size=n); a0 = g.normal(size=n) / math.sqrt(n); y = 1.0
        def two_steps(eta_a, eta_b):
            a, b = a0.copy(), 0.0
            for _ in range(2):                                # sign-gradient steps, the large-width limit of Adam
                err = b * (a @ x) - y
                a, b = a - eta_a * np.sign(err * b * x), b - eta_b * np.sign(err * (a @ x))
            return abs((a - a0) @ x), abs(b)                  # feature change through A, and the size of B
        (fa_eq, b_eq), (fa_plus, b_plus) = two_steps(0.01, 0.01), two_steps(1.0 / n, 0.01)
        rows.append((n, fa_eq, fa_plus, b_eq))
    return rows


def p35_distill():
    xs = np.linspace(-6, 6, 601)
    teacher = 0.5 * np.exp(-0.5 * (xs + 2.5) ** 2 / 0.36) + 0.5 * np.exp(-0.5 * (xs - 2.5) ** 2 / 0.36)
    teacher /= teacher.sum()
    def student(mu, s): w = np.exp(-0.5 * (xs - mu) ** 2 / s ** 2); return w / w.sum()
    grid = [(mu, s) for mu in np.linspace(-4, 4, 161) for s in np.linspace(0.2, 4, 191)]
    with np.errstate(divide='ignore', over='ignore'):        # students with zero mass where the teacher has mass
        fwd = min(grid, key=lambda t: p35_kl(teacher, student(*t)))
        rev = min(grid, key=lambda t: p35_kl(student(*t), teacher))
    ll = lambda t: float(student(*t) @ np.log(teacher + 1e-300))   # teacher log-likelihood of student samples
    # On-policy distillation gradient: E_s[(log s - log t) d log s] equals d KL(s || t); check by finite differences.
    mu, s, h = 1.0, 1.0, 1e-5
    sp = student(mu, s); score = (xs - mu) / s ** 2 - np.sum(sp * (xs - mu) / s ** 2)
    est = np.sum(sp * (np.log(sp) - np.log(teacher)) * score)
    fd = (p35_kl(student(mu + h, s), teacher) - p35_kl(student(mu - h, s), teacher)) / (2 * h)
    return fwd, rev, ll(fwd), ll(rev), est, fd


def p35_pessimism(trials=400, n_pairs=300, seed=352):
    g = np.random.default_rng(seed)
    phi = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.6, 0.0], [0.0, 0.0, 1.0]])  # 4 candidate responses
    theta = np.array([1.0, 0.8, 0.7])                       # true linear reward
    true_r = phi @ theta
    regret_mle, regret_pess, pick_rare = [], [], 0
    for _ in range(trials):
        pairs = g.integers(0, 3, size=(n_pairs, 2))           # comparisons cover responses 0-2 well ...
        rare = g.integers(0, n_pairs, 3); pairs[rare, 0] = 3     # ... and response 3 only three times
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        dphi = phi[pairs[:, 0]] - phi[pairs[:, 1]]
        y = (g.random(len(pairs)) < 1 / (1 + np.exp(-dphi @ theta))).astype(float)
        th = np.zeros(3)
        for _ in range(200):                                  # Newton steps for the Bradley-Terry MLE with a small ridge
            p = 1 / (1 + np.exp(-dphi @ th)); W = p * (1 - p)
            H = dphi.T @ (W[:, None] * dphi) + 1e-3 * np.eye(3); th -= np.linalg.solve(H, dphi.T @ (p - y) + 1e-3 * th)
        Sigma = dphi.T @ dphi / len(pairs) + 1e-3 * np.eye(3)
        width = np.sqrt(np.einsum('ij,jk,ik->i', phi - phi.mean(0), np.linalg.inv(Sigma), phi - phi.mean(0)) / len(pairs))
        a_mle = int(np.argmax(phi @ th)); a_pess = int(np.argmax(phi @ th - 2.0 * width))
        regret_mle.append(true_r.max() - true_r[a_mle]); regret_pess.append(true_r.max() - true_r[a_pess]); pick_rare += a_mle == 3
    return true_r, np.mean(regret_mle), np.mean(regret_pess), pick_rare / trials


def p35_ensembles(n_list=(4, 16, 64, 256), M=8, reps=4000, seed=353):
    g = np.random.default_rng(seed); out = {}
    for n in n_list:
        true = g.normal(size=(reps, n))
        shared = 0.5 * g.standard_t(1.5, size=(reps, n))       # error common to every member (shared data)
        indep = 0.5 * g.standard_t(1.5, size=(reps, n, M))     # member-specific error
        single = true + shared + indep[..., 0]
        mean_ens = true + shared + indep.mean(-1)
        idx = lambda s: np.take_along_axis(true, s.argmax(1)[:, None], 1).mean()
        indep_only = true + indep.mean(-1)                     # an ensemble whose members share no error
        out[n] = (idx(single), idx(mean_ens), idx(indep_only))
    return out


def p35_pg_variance(n_prompts=200, G=4, reps=3000, seed=354):
    g = np.random.default_rng(seed)
    K = 4; z = g.normal(size=(n_prompts, K)); P = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    difficulty = g.uniform(-3, 3, n_prompts)                  # prompt-level offsets dominate reward variance
    R = difficulty[:, None] + g.normal(size=(n_prompts, K))   # expected reward of each response
    true = P * (R - (P * R).sum(1, keepdims=True))            # exact gradient with respect to the logits
    est = {"no baseline": [], "constant": [], "leave-one-out": []}
    for _ in range(reps):
        j = g.integers(n_prompts); a = np.array([g.choice(K, p=P[j]) for _ in range(G)])
        r = R[j, a] + g.normal(0, 0.5, G)                     # noisy observed rewards
        score = np.eye(K)[a] - P[j]                           # d log pi(a) / d logits
        loo = (r.sum() - r) / (G - 1)
        for name, b in (("no baseline", 0.0), ("constant", difficulty.mean()), ("leave-one-out", loo)):
            est[name].append(((r - b)[:, None] * score).mean(0) - true[j])   # all three are unbiased
    return {k: float(np.mean(np.sum(np.array(v) ** 2, 1))) for k, v in est.items()}


s0, kl_sft, kl_rl, kl_min = p35_razor()
print(f"razor: base success {s0:.3f}; KL to base at success 0.9: SFT {kl_sft:.3f}, RL {kl_rl:.3f}, minimum possible {kl_min:.3f}")
for n, fa_eq, fa_plus, b_size in p35_lora_plus():
    print(f"LoRA+ width {n:5d}: change of the feature a.x, equal rates {fa_eq:.2f}, eta_a = 1/n {fa_plus:.3f}; |b| {b_size:.2f}")
fwd, rev, ll_f, ll_r, est, fd = p35_distill()
print(f"distillation: forward-KL student mu {fwd[0]:+.2f} sd {fwd[1]:.2f}; reverse-KL student mu {rev[0]:+.2f} sd {rev[1]:.2f}")
print(f"  teacher log-likelihood of student samples: forward {ll_f:.2f}, reverse {ll_r:.2f}; on-policy gradient {est:.5f} vs finite difference {fd:.5f}")
true_r, reg_mle, reg_pess, rare = p35_pessimism()
print(f"pessimism: true rewards {np.round(true_r, 2)}; regret greedy MLE {reg_mle:.3f}, pessimistic {reg_pess:.3f}; MLE picks the rare response {rare:.2f}")
for n, (s, m, i) in p35_ensembles().items():
    print(f"ensembles, best of {n:3d}: true reward selected by single RM {s:+.3f}, mean of 8 sharing errors {m:+.3f}, mean of 8 independent {i:+.3f}")
print("policy-gradient estimator error (mean squared, per prompt block):", {k: round(v, 2) for k, v in p35_pg_variance().items()})
```

## Implementation laboratory

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# Masked SFT loss with global token normalization across microbatches.
def sft_loss(logits, input_ids, loss_mask, global_tokens):
    # logits[:, i] predicts input_ids[:, i + 1]; loss_mask marks assistant tokens (targets).
    logp = F.log_softmax(logits[:, :-1].float(), -1)
    tgt = input_ids[:, 1:]; m = loss_mask[:, 1:].float()
    nll = -logp.gather(-1, tgt[..., None]).squeeze(-1)
    return (nll * m).sum() / global_tokens
V = 50; ids = torch.randint(0, V, (2, 10)); mask = torch.zeros(2, 10, dtype=torch.long); mask[:, 6:] = 1
logits = torch.randn(2, 10, V)
total = int(mask[:, 1:].sum())
full = sft_loss(logits, ids, mask, total)
micro = sum(sft_loss(logits[i:i + 1], ids[i:i + 1], mask[i:i + 1], total) for i in range(2))
print("global-normalized loss equals sum of microbatch losses:", torch.allclose(full, micro))

# LoRA: zero update at initialization, merged weights equal the adapter path.
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__(); self.base = base; self.base.weight.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r)); self.scale = alpha / r
    def forward(self, x): return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T
    def merged(self): return self.base.weight + self.scale * self.B @ self.A
lin = nn.Linear(64, 32, bias=False); lora = LoRALinear(lin)
x = torch.randn(5, 64)
print("zero update at init:", torch.allclose(lora(x), lin(x)))
with torch.no_grad(): lora.B.normal_()
print("merge matches:", torch.allclose(lora(x), x @ lora.merged().T, atol=1e-5),
      " trainable:", lora.A.numel() + lora.B.numel(), "of", lin.weight.numel())

# Bradley-Terry reward model on synthetic preferences; reward differences are identified, offsets are not.
d = 16; w_true = torch.randn(d)
def pairs(n):
    a, b = torch.randn(n, d), torch.randn(n, d)
    p = torch.sigmoid(a @ w_true - b @ w_true)
    win = torch.rand(n) < p
    return torch.where(win[:, None], a, b), torch.where(win[:, None], b, a)
rm = nn.Linear(d, 1); opt = torch.optim.Adam(rm.parameters(), 1e-2)
for _ in range(500):
    yw, yl = pairs(512)
    loss = -F.logsigmoid(rm(yw) - rm(yl)).mean(); opt.zero_grad(); loss.backward(); opt.step()
yw, yl = pairs(5000)
acc = (rm(yw) > rm(yl)).float().mean().item(); oracle = ((yw @ w_true) > (yl @ w_true)).float().mean().item()
print(f"held-out pairwise accuracy {acc:.3f} (Bayes-optimal {oracle:.3f}); cosine(w, w_true) "
      f"{F.cosine_similarity(rm.weight[0], w_true, 0).item():.3f}; bias (unidentified) {rm.bias.item():.3f}")

# The KL-regularized optimal policy pi* ∝ pi_ref exp(r / beta), checked by direct optimization.
K = 6; pi_ref = torch.softmax(torch.randn(K), 0); r = torch.randn(K); beta = 0.5
pi_star = pi_ref * torch.exp(r / beta); pi_star /= pi_star.sum()
logits = torch.zeros(K, requires_grad=True); opt = torch.optim.Adam([logits], 0.05)
for _ in range(3000):
    pi = torch.softmax(logits, 0)
    obj = (pi * r).sum() - beta * (pi * (pi.log() - pi_ref.log())).sum()
    opt.zero_grad(); (-obj).backward(); opt.step()
print("optimized policy equals closed form:", torch.allclose(torch.softmax(logits, 0), pi_star, atol=1e-3))
print("implied reward beta*log(pi*/pi_ref) differs from r by a constant:",
      torch.allclose(beta * torch.log(pi_star / pi_ref) - r, (beta * torch.log(pi_star / pi_ref) - r)[0].expand(K), atol=1e-5))

# Best-of-n KL from the base policy: log n - (n - 1) / n.
for n in [2, 4, 16, 64]:
    print(f"best-of-{n}: KL = {math.log(n) - (n - 1) / n:.3f} nats")

# Token-level shaped rewards for one response: KL penalty per token, reward-model score at the end.
logp_old = torch.tensor([-1.2, -0.4, -2.0, -0.3]); logp_ref = torch.tensor([-1.0, -0.6, -2.5, -0.3]); rm_score = 1.7
shaped = -0.1 * (logp_old - logp_ref); shaped[-1] += rm_score
print("shaped per-token rewards:", shaped.numpy().round(3))
```

## Interview questions with model answers

**"Why mask the prompt in SFT, and how should the loss be normalized?"** The model should learn to generate responses, not user turns; prompt tokens still shape representations through attention. Normalize by the global count of response tokens across microbatches and devices (or per sequence, deliberately), since the choice changes the weighting of long and short responses.

**"Why does LoRA initialize $B$ to zero?"** So the adapted model equals the pretrained model at the start; with $A$ random, $B$ receives nonzero gradients and the update grows from zero. If both were zero, neither would get gradients.

**"Derive the reward-model loss."** Bradley-Terry: $P(y_w\succ y_l)=\sigma(r_w-r_l)$; maximum likelihood gives $-\log\sigma(r_w-r_l)$. Only differences are identified.

**"What is reward overoptimization?"** As the policy is optimized against a learned reward, the proxy reward keeps rising while true quality peaks and falls, because optimization selects outputs where the reward model errs upward. KL penalties, ensembles, fresh labels, and early stopping mitigate it.

**"What is the optimal policy for the KL-regularized RLHF objective?"** $\pi^\ast\propto\pi_{\text{ref}}\exp(r/\beta)$, obtained by rewriting the objective as $-\beta D_{\mathrm{KL}}(\pi\Vert\pi^\ast)$ plus a constant; it cannot be sampled directly because of the normalizer.

**"Name three RLHF PPO bugs that silently break training."** An off-by-one shift aligning log-probabilities and rewards with the wrong tokens; reward model or reference in training mode with dropout; KL penalty with the wrong sign or double-counted; template or stop-token mismatches between models.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Post-training is the area in which research-scientist and research-engineer interviews at language-model labs go deepest, and the questions below are typical of that depth: estimators, scaling of overoptimization, and implementation details that silently change results.

**Q1 (math). "What is the KL divergence between best-of-$n$ sampling and the base policy?"** Best-of-$n$ draws $n$ samples from $\pi_{\text{ref}}$ and returns the one with the highest reward. If rewards are continuous and distinct, the selected sample's rank among the $n$ is the top, and the probability of selecting a response at reward quantile $u$ is $nu^{n-1}$ times its base probability. The KL divergence from the base policy is then $\mathbb{E}[\log nu^{n-1}]=\log n+(n-1)\mathbb{E}[\log u]$ with $u\sim\mathrm{Beta}(n,1)$, for which $\mathbb{E}[\log u]=-1/n$, giving $\mathrm{KL}=\log n-(n-1)/n$ (Stiennon et al., 2020; Beirami et al., 2024, show this is an upper bound in general when responses can tie). For $n=16$ it is about $1.83$ nats; for $n=256$, $4.55$. The formula is useful for comparing best-of-$n$ with RL at equal KL budgets, as in Gao et al.'s overoptimization study (Q3), and for reasoning about how far rejection-sampling fine-tuning moves the model per round.

**Q2 (math). "In RLHF code, the KL penalty is estimated per token from samples. Which estimator should you use?"** For samples $x\sim\pi$ and the ratio $\rho=\pi_{\text{ref}}(x)/\pi(x)$, the naive estimator $k_1=-\log\rho$ is unbiased for $\mathrm{KL}(\pi\Vert\pi_{\text{ref}})$ but has high variance and is negative for many samples, which is confusing when logged. Schulman's $k_3=(\rho-1)-\log\rho$ is also unbiased, since $\mathbb{E}_\pi[\rho-1]=0$, and is always non-negative because $\log\rho\le\rho-1$; it has lower variance when the two policies are close. $k_2=\tfrac12(\log\rho)^2$ is biased but low-variance. Which one to use also depends on whether the KL is added to the reward (as in PPO-based RLHF, where the per-token penalty $-\beta\log(\pi/\pi_{\text{ref}})$ is part of the return) or used directly as a loss term whose gradient is taken (as in GRPO), because the gradient of an estimator is not necessarily an unbiased estimate of the KL's gradient; several published implementations were found to optimize a different divergence than intended for this reason. In the laboratory, for two nearby categorical policies with true KL $0.047$, both estimators have the right mean, but $k_1$ has standard deviation $0.31$ and is negative on half of the samples, while $k_3$ has standard deviation $0.072$ and is never negative.

**Q3 (depth). "How does reward overoptimization scale with the distance from the initial policy?"** Gao, Schulman, and Hilton (2023) trained a large "gold" reward model as ground truth, trained smaller proxy reward models on its labels, and optimized policies against the proxies, measuring gold reward as a function of $d=\sqrt{\mathrm{KL}(\pi\Vert\pi_{\text{init}})}$. The gold reward first rises and then falls, while proxy reward keeps rising. For best-of-$n$ the gold reward fitted $d(\alpha-\beta d)$, and for RL $d(\alpha-\beta\log d)$, with coefficients that improved smoothly with proxy reward-model size and data. The practical lessons are that more optimization is not monotonically better, that the KL from the initial policy is a natural axis for comparing runs, that a larger and better reward model delays the peak, and that early stopping or a KL penalty should be tuned by evaluations independent of the proxy reward, such as human preference or a held-out judge.

**Q4 (stats). "Annotators agree on preference labels about 65–75% of the time. What does that imply for reward-model accuracy and training?"** If two annotators agree on 70% of pairs, the labels contain substantial noise or genuine disagreement, and a reward model cannot be expected to agree with held-out human labels much more often than humans agree with each other; held-out reward-model accuracies around 65–75% are typical for this reason. Interpreting reward-model accuracy therefore requires the inter-annotator agreement as a reference. With symmetric label noise at rate $\eta$, the Bradley–Terry loss is biased towards smaller reward differences, but the ranking of responses is preserved in expectation, so noise mostly reduces the effective signal. Remedies include collecting several labels per pair and modelling disagreement, filtering pairs with low agreement or small quality differences, margin-aware losses that use annotators' confidence ratings, and ensembles of reward models whose disagreement flags uncertain regions where the policy should not be optimized hard.

**Q5 (depth). "Why do RLHF-trained models produce longer answers, and how do you control it?"** Human raters and reward models trained on their labels tend to prefer longer, more detailed responses, partly for real quality reasons and partly as a bias. RL then finds that length increases reward cheaply: Singhal et al. (2023) found that a large share of RLHF's reward improvement could be explained by length alone. Controls include length penalties in the reward, length-normalized or length-controlled evaluation (for example length-controlled AlpacaEval, which regresses out length), reward models trained with length-balanced data or with a separate head that absorbs length, and constraints on response length during RL. The broader lesson is that every proxy reward has cheap correlates, such as length, formatting, confident tone, or agreeing with the user (sycophancy), which optimization will exploit, so evaluations must specifically check for them.

**Q6 (debugging). "You pack several SFT examples into one 4,096-token sequence. Validation loss looks fine, but the model sometimes continues answers with unrelated content. What is wrong?"** Packing without separating examples lets tokens of one example attend to the previous examples in the same sequence, so the model learns to condition on unrelated text and to predict the start of the next example after an end-of-turn token. The fix is a block-diagonal attention mask (in FlashAttention, variable-length "cu_seqlens" kernels) so each example attends only to itself, resetting position indices at each example's start, and masking the loss on the transition between examples. Loss normalization also changes with packing: averaging over all tokens in a packed batch weights long examples more than averaging per example, which can be a deliberate choice but should be consistent between experiments. A quick test is to evaluate the packed model on single, unpacked examples and compare with the packed validation loss.

**Q7 (math). "How much memory does it take to fine-tune a 65-billion-parameter model with QLoRA?"** QLoRA (Dettmers et al., 2023) stores the frozen base weights in 4-bit NormalFloat (NF4), a quantization grid matched to normally distributed weights, with block-wise scales that are themselves quantized ("double quantization"), costing about 4.1 bits per parameter, so $65\times10^9\times4.1/8\approx33$ GB. LoRA adapters are trained in 16-bit with their optimizer states; at rank 64 on all linear layers they add roughly 0.4% of the parameters, a few gigabytes with Adam states. Activations are reduced with gradient checkpointing, and paged optimizers move optimizer states to CPU memory during spikes. Together this fits on a single 48 GB GPU, against about 1,040 GB for full fine-tuning with Adam at 16 bytes per parameter (16-bit weights and gradients, 32-bit master weights and two moments), plus activations; the QLoRA paper quotes "more than 780 GB" for regular 16-bit fine-tuning. The quality of QLoRA fine-tuning was reported to match 16-bit LoRA on the tested benchmarks; the base model's 4-bit quantization still affects inference unless the adapters are merged into a higher-precision copy.

**Q8 (depth). "In PPO-based RLHF the reward arrives only at the end of the response. How are per-token advantages computed?"** The return for each token is the sequence-level reward model score assigned to the final token, plus a per-token KL penalty $-\beta\log(\pi(a_t\mid s_t)/\pi_{\text{ref}}(a_t\mid s_t))$ at every token. A value model, usually initialized from the reward model, predicts the expected return from each prefix, and GAE (Chapter 27) computes per-token advantages from the TD errors $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, typically with $\gamma=1$ and $\lambda=0.95$. With a sparse terminal reward, credit reaches early tokens only through the value function, so a poor value model makes the per-token signal noisy, which is one motivation for value-free methods such as GRPO (Chapter 36) that assign the same sequence-level advantage to every token. Implementation pitfalls are applying the value loss to prompt tokens, misaligning the reward with the end-of-sequence token when responses are padded, and whitening advantages over padded positions.

**Q9 (depth). "What is the 'alignment tax,' and how is forgetting limited during post-training?"** Post-training can reduce performance on capabilities that the fine-tuning data do not exercise, such as some benchmarks, calibration, or languages, a cost called the alignment tax. InstructGPT observed regressions on public NLP benchmarks after RLHF and reduced them by mixing pre-training gradients into the PPO objective (PPO-ptx). Other controls are the KL penalty to the reference model, which limits how far the policy moves; including diverse data, including general capabilities, in SFT; LoRA or other parameter-efficient methods, which change fewer parameters (with mixed evidence on forgetting); and checkpoint averaging between the fine-tuned and base models ("model soups"), which can recover base capabilities while keeping much of the alignment gain. Measuring the tax requires a broad evaluation suite before and after each stage, not only the target behaviours.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: KL of best-of-n with continuous rewards equals log n - (n-1)/n.
for n in (4, 16, 256):
    u = rng.beta(n, 1, 1_000_000)          # quantile of the selected sample
    print(f"Q1 n={n:>3}: Monte Carlo KL {np.mean(np.log(n * u ** (n - 1))):.4f}, formula {np.log(n) - (n - 1) / n:.4f}")

# Q2: bias and variance of the k1 and k3 KL estimators for two nearby categorical policies.
V = 50; logits = rng.standard_normal(V); pi = np.exp(logits) / np.exp(logits).sum()
ref_logits = logits + 0.3 * rng.standard_normal(V); ref = np.exp(ref_logits) / np.exp(ref_logits).sum()
true_kl = np.sum(pi * np.log(pi / ref)); x = rng.choice(V, 1_000_000, p=pi); rho = ref[x] / pi[x]
k1 = -np.log(rho); k3 = (rho - 1) - np.log(rho)
print(f"Q2 true KL {true_kl:.4f}; k1 mean {k1.mean():.4f} sd {k1.std():.4f} (negative {np.mean(k1 < 0):.2f}); k3 mean {k3.mean():.4f} sd {k3.std():.4f} (min {k3.min():.2e})")

# Q4: Bradley-Terry probabilities are invariant to adding a constant to all rewards.
r = torch.tensor([1.0, 0.2]); print("Q4 BT probability, shifted by 5:", torch.sigmoid(r[0] - r[1]).item(), torch.sigmoid((r[0] + 5) - (r[1] + 5)).item())

# Q6: packing without a block-diagonal mask lets the second example attend to the first.
S1, S2 = 5, 4; causal = torch.ones(S1 + S2, S1 + S2).tril().bool()
block = causal.clone(); block[S1:, :S1] = False
print("Q6 attention links from example 2 to example 1, plain causal vs block mask:", int(causal[S1:, :S1].sum()), int(block[S1:, :S1].sum()))

# Q7: QLoRA memory arithmetic.
print(f"Q7 NF4 base weights {65e9 * 4.127 / 8 / 1e9:.1f} GB; full 16-bit fine-tuning state {65e9 * 16 / 1e9:.0f} GB")
```

### Worked chains on forgetting, adapters, distillation and reward statistics

**Q10 (depth). "SFT and RL reach the same accuracy on a new task, but the SFT model lost more of its general abilities. Why?"** Forgetting tracks the KL between the fine-tuned and base policy on the new task's inputs. Among all policies that reach a target success rate, the closest to the base rescales the base within the successful and unsuccessful sets (the information projection). On-policy policy gradient raises responses in proportion to how often the policy already produces them, so it stays near that projection; SFT moves toward the demonstrator's distribution, however far it is. In the laboratory, at success 0.9, SFT on rare-but-correct demonstrations ends 2.912 nats from the base, policy gradient 0.407, the minimum 0.381. Mitigations for SFT follow: use self-generated filtered data, mix in data from the base distribution, or regularise toward the base in KL.

**Q11 (math). "Why should LoRA's $B$ matrix have a larger learning rate than $A$?"** With Adam-like updates, each coordinate of $A$ moves by about $\eta_A$, and the feature $Ax$ sums $n$ such changes aligned with $x$, so it changes by $\Theta(\eta_An)$; $B$'s output changes by $\Theta(\eta_B)$. Keeping both $\Theta(1)$ as width grows requires $\eta_B/\eta_A=\Theta(n)$. In the laboratory, equal rates change the feature by 1.91, 8.06 and 32.50 at widths 256, 1,024 and 4,096; scaling $\eta_A$ as $1/n$ keeps it near 0.79. In practice the ratio is tuned (LoRA+ reports good values from $2^1$ to $2^4$ depending on model and initialisation).

**Q12 (depth). "Distil a 70B chat model into a 7B one: forward KL, reverse KL, or on-policy distillation?"** Forward KL on teacher-forced text is mode-covering; a small student spreads mass between the teacher's modes and produces samples the teacher would not (in the laboratory the forward-KL student sits between two modes, with teacher log-likelihood $-8.24$ against $-5.51$ for the reverse-KL student, which locks onto one mode). Reverse KL suits generation but must be estimated on student samples; its gradient is policy gradient with per-token reward $-\log(s/t)$, which is on-policy distillation. Start with sequence-level SFT on teacher outputs for format and coverage, then on-policy distillation; it also fixes exposure bias because training prefixes come from the student.

**Q13 (stats). "Why does greedy optimisation of a learned reward overfit, in statistical terms, and what is the principled fix?"** The reward estimate is accurate only in directions spanned by the comparison data (the MLE error is small in the norm of the comparison covariance). The policy's argmax is drawn toward directions with large positive estimation error, which are the poorly covered ones. A pessimistic policy maximises a lower confidence bound, subtracting a multiple of the uncertainty width in the inverse-covariance norm (Zhu, Jiao and Jordan, 2023). In the laboratory the greedy policy picks a rarely compared response in 44 percent of datasets and has regret 0.186; the pessimistic one has 0.133. KL regularisation toward the data-generating policy is the practical cousin of this fix.

**Q14 (depth). "Would an ensemble of five reward models solve reward hacking?"** It reduces the independent part of the error and leaves the shared part, which the optimiser then exploits. Members fine-tuned from the same pretrained model share most of their errors; diversity of pretraining helps more than diversity of fine-tuning seeds (Eisenstein et al., 2023), and no ensemble eliminated hacking in their experiments. In the laboratory, with shared and independent heavy-tailed errors of equal scale, an eight-member mean improves the true reward of the best-of-$n$ choice at every $n$ (for example $+0.643$ against $+0.555$ at $n=4$) but still declines as $n$ grows. Combine ensembles with KL limits, early stopping on independent evaluations and fresh labels on policy outputs.

**Q15 (math). "Your RLHF run uses REINFORCE with a running-mean baseline and is very noisy. What would you change?"** Most reward variance is between prompts, and a constant or running-mean baseline cannot remove it. Sample several responses per prompt and use a leave-one-out baseline, which is independent of the response it is applied to and so keeps the gradient unbiased. In the laboratory the mean squared gradient error falls from 0.57 (no baseline) and 0.56 (constant baseline) to 0.18 with leave-one-out. A learned critic helps only if it predicts outcomes from partial responses better than the group average does.

## Exercises

**Exercise 35.1.** A batch has two conversations with 10 and 990 response tokens. Compare the weight of each token under per-sequence and per-token normalization.

*Solution.* Per-sequence: each sequence's mean counts equally, so a token in the short response has weight $\frac12\cdot\frac1{10}=0.05$ and in the long one $\frac12\cdot\frac{1}{990}\approx0.0005$. Per-token: every token has weight $\frac{1}{1000}$.

**Exercise 35.2.** Compute LoRA's trainable parameters for rank 16 applied to the four attention projections and three MLP matrices of a layer with $D=4096$ and MLP width 11,008, over 32 layers.

*Solution.* Attention: $4\cdot16\cdot(4096+4096)=524{,}288$. MLP: gate and up $2\cdot16\cdot(4096+11008)=483{,}328$, down $16\cdot(11008+4096)=241{,}664$. Per layer $1{,}249{,}280$, total about 40 million, about 0.6% of a 6.7B model.

**Exercise 35.3.** Show that adding a prompt-dependent constant $c(x)$ to the reward does not change the KL-regularized optimal policy.

*Solution.* $\pi^\ast\propto\pi_{\text{ref}}e^{(r+c(x))/\beta}=e^{c(x)/\beta}\pi_{\text{ref}}e^{r/\beta}$; the factor cancels in normalization.

**Exercise 35.4.** Why does the RLHF reward model read the hidden state at the final token?

*Solution.* With causal attention, only the final position has attended to the whole prompt and response, so its hidden state summarizes the full sequence; earlier positions cannot see later tokens.

**Exercise 35.5.** During PPO, the first-epoch ratio $\pi_\theta/\pi_{\text{old}}$ is around 1.3 on average before any update. What is wrong?

*Solution.* The log-probabilities at training time do not match those at generation time: different dropout state, temperature or top-$p$ applied at sampling but not in the recomputation, different precision or kernels, or misaligned token indices. The ratio must be exactly 1 before the first update.

**Exercise 35.6.** Show that the information projection of $\pi_0$ onto $\{\pi:\pi(C)\ge c\}$, for $c>\pi_0(C)$, has KL equal to the binary divergence $c\log\frac c{s_0}+(1-c)\log\frac{1-c}{1-s_0}$, and evaluate it for the laboratory's $s_0=0.492$ and $c=0.9$.

*Solution.* By the chain rule, $\mathrm{KL}(\pi\Vert\pi_0)=\mathrm{KL}(\mathrm{Bern}(c)\Vert\mathrm{Bern}(s_0))+c\thinspace\mathrm{KL}(\pi_{\mid C}\Vert\pi_{0\mid C})+(1-c)\thinspace\mathrm{KL}(\pi_{\mid\bar C}\Vert\pi_{0\mid\bar C})$, minimised by equal conditionals. Numerically $0.9\log(0.9/0.492)+0.1\log(0.1/0.508)=0.5436-0.1625\approx0.381$, the laboratory's minimum.

**Exercise 35.7.** Derive $\nabla_\theta\mathrm{KL}(s_\theta\Vert t)=\mathbb E_{s_\theta}[\log(s_\theta/t)\nabla\log s_\theta]$.

*Solution.* $\nabla\sum_ys_\theta(y)\log\frac{s_\theta(y)}{t(y)}=\sum_y\nabla s_\theta(y)\log\frac{s_\theta}{t}+\sum_ys_\theta\nabla\log s_\theta$. The second sum is $\sum_y\nabla s_\theta=\nabla1=0$; the first is $\mathbb E_{s_\theta}[\log(s_\theta/t)\nabla\log s_\theta]$.

**Exercise 35.8.** For three responses ranked $a\succ b\succ c$ with rewards $(1,0,-1)$, compute the Plackett–Luce probability of this ranking and compare it with the product of the three pairwise Bradley–Terry probabilities.

*Solution.* $\frac{e^1}{e^1+e^0+e^{-1}}\cdot\frac{e^0}{e^0+e^{-1}}=0.665\times0.731=0.486$. The pairwise product is $\sigma(1)\sigma(2)\sigma(1)=0.731\times0.881\times0.731=0.471$. They differ because the pairwise product counts the comparisons as independent events, which they are not under the ranking model.

**Exercise 35.9.** Show that the leave-one-out baseline keeps the policy-gradient estimator unbiased, while a baseline that includes the response's own reward scales its expectation by $(G-1)/G$.

*Solution.* $\mathbb E[(R_i-b_i)\nabla\log\pi(y_i)]=\mathbb E[R_i\nabla\log\pi(y_i)]-\mathbb E[b_i]\mathbb E[\nabla\log\pi(y_i)]$ when $b_i$ is independent of $y_i$, and the score has mean zero. With $b_i=\frac1G\sum_jR_j$, the term $\frac1GR_i$ is not independent and contributes $-\frac1G\mathbb E[R_i\nabla\log\pi(y_i)]$, leaving a factor $1-\frac1G$.

## Fundamentals and follow-up

### Masked supervised losses

**Fundamentals.** A sequence has five tokens, three in the prompt and two in the answer. When training only on answer tokens, which labels contribute?

**Follow-up.** Example A has two supervised losses 1 and 3. Example B has one loss 5. Compare a mean over tokens with a mean over examples and say what each weights equally.

### Worked solutions

**Fundamentals.** The two answer labels contribute. The three prompt tokens still serve as conditioning input when predicting the answer.

**Follow-up.** The token mean is $(1+3+5)/3=3$. The example mean is $((1+3)/2+5)/2=3.5$. The first gives each supervised token equal weight, while the second gives each example equal weight even when examples have different answer lengths.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS336 (Spring 2026)](source:C05); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Foundations of Large Language Models* ([B09](source:B09)) covers instruction tuning and alignment; *Reinforcement Learning: An Overview* ([B08](source:B08)) treats RLHF as RL. Lambert, *Reinforcement Learning from Human Feedback* (2025, freely available online), is a book-length treatment. Primary sources: Christiano et al., "Deep reinforcement learning from human preferences" (2017); Ziegler et al., "Fine-tuning language models from human preferences" (2019); Stiennon et al., "Learning to summarize from human feedback" (2020); Ouyang et al., "Training language models to follow instructions with human feedback" (InstructGPT, 2022); Bai et al., "Training a helpful and harmless assistant with RLHF" and "Constitutional AI" (2022); Wei et al., "FLAN" (2022); Zhou et al., "LIMA" (2023); Hu et al., "LoRA" (2022); Dettmers et al., "QLoRA" (2023); Biderman et al., "LoRA learns less and forgets less" (2024); Gao, Schulman, and Hilton, "Scaling laws for reward model overoptimization" (2023); Lambert et al., "RewardBench" (2024); Huang et al., "The N+ implementation details of RLHF with PPO" (2024).

For the theory sections added in November 2026: Shenfeld, Pari and Agrawal, "RL's razor: why online reinforcement learning forgets less" (2025, arXiv:2509.04259); Chu et al., "SFT memorizes, RL generalizes" (2025, arXiv:2501.17161); Hayou, Ghosh and Yu, "LoRA+" (2024, arXiv:2402.12354); Liu et al., "DoRA" (2024, arXiv:2402.09353); Biderman et al., "LoRA learns less and forgets less" (2024, arXiv:2405.09673); Agarwal et al., "On-policy distillation of language models" (GKD, 2024, arXiv:2306.13649); Gu et al., "MiniLLM" (2024, arXiv:2306.08543); Zhu, Jiao and Jordan, "Principled reinforcement learning with human feedback from pairwise or K-wise comparisons" (2023, arXiv:2301.11270); Zhang et al., "Generative verifiers" (2024, arXiv:2408.15240); Mahan et al., "Generative reward models" (2024, arXiv:2410.12832); Gunjal et al., "Rubrics as rewards" (2025, arXiv:2507.17746); Eisenstein et al., "Helping or herding?" (2023, arXiv:2312.09244); Ramé et al., "WARM" (2024, arXiv:2401.12187); Ahmadian et al., "Back to basics: revisiting REINFORCE-style optimization" (2024, arXiv:2402.14740); Lambert et al., "Tülu 3" (2024, arXiv:2411.15124); Guan et al., "Deliberative alignment" (2024, arXiv:2412.16339). The 2023–2025 papers were read in their abstracts and, for the LoRA+ scaling argument and reported ratios, in the HTML version.
