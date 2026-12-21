# Policy gradients, actor-critic methods, TRPO, and PPO

A policy tells an agent how to choose an action from its current state. For a robot, the action might be a motor torque. For a game agent, it might be one of several moves. In policy-gradient methods we train the rule that chooses those actions directly. We sample what happens when the agent follows the rule, then use the rewards to estimate how a small change to the rule would affect its average return. The challenge is to do that when the environment itself may be impossible to differentiate.

## The policy-gradient theorem

### The objective

Let $\theta$ be the policy parameters and $\pi_\theta(a\mid s)$ the probability of choosing action $a$ in state $s$. Begin with a finite horizon of $T$ actions. The trajectory $\tau=(s_0,a_0,r_1,s_1,\ldots,s_T)$ contains states, actions, and observed rewards. Write $\rho_0$ for the initial-state law and $P(s',r\mid s,a)$ for the environment's joint law of next state and reward. The controller chooses the action, then the environment draws the next reward and state. Thus the trajectory probability is the product

```math
p_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}
         \pi_\theta(a_t\mid s_t)P(s_{t+1},r_{t+1}\mid s_t,a_t).
```

For a fixed discount $\gamma$, let $R(\tau)=\sum_{t=0}^{T-1}\gamma^t r_{t+1}$ and $J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$. The objective changes with $\theta$ because the policy changes how often we see each trajectory.

### The log-derivative trick

First suppose the possible trajectories form a finite set and that the policy gives positive probability to its available actions, with a fixed set of available actions at each state. We can differentiate the sum for $J$ term by term. Wherever $p_\theta(\tau)>0$, differentiating its logarithm gives $\nabla_\theta\log p_\theta(\tau)=\nabla_\theta p_\theta(\tau)/p_\theta(\tau)$. Therefore

```math
\begin{aligned}
\nabla_\theta J
&=\sum_\tau R(\tau)\nabla_\theta p_\theta(\tau)\\
&=\sum_\tau p_\theta(\tau)R(\tau)\nabla_\theta\log p_\theta(\tau).
\end{aligned}
```

Trajectories with zero probability under the fixed environment contribute zero. For continuous variables the sum becomes an integral and the identity still works when differentiation may pass under the integral, for example when the probability derivatives times the return are bounded in magnitude locally by an integrable function and the support stays fixed.

Taking the log of the trajectory probability turns the product into a sum. The initial-state and environment terms contribute no parameter derivative when $\rho_0$ and $P$ are independent of $\theta$. Only the policy terms remain:

```math
\nabla_\theta J=\mathbb E_{\tau\sim p_\theta}
\left[R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
```

This is the REINFORCE estimator (Williams, 1992). You can estimate the expectation from sampled trajectories. Computing the estimator only requires the return of each sampled trajectory and the gradient of the log-probabilities of its actions. You never had to take a derivative of the environment transition.

**Quick exercise.** In a one-step problem, action A pays $1$ and action B pays $0$. The probability of A is $p=1/(1+e^{-u})$ for a policy parameter $u$. At $u=0$, find the exact gradient, and then compute the expectation of the REINFORCE estimate.

**Solution.** The expected reward is $J(u)=p$. Its derivative is $p(1-p)=1/4$ at $u=0$. Sampling A gives return $1$ and score $d\log p/du=(1/p)p(1-p)=1-p=1/2$. Sampling B gives return zero, hence a zero estimate. Each action occurs with probability $1/2$, so the estimator averages to $(1/2)(1/2)=1/4$.

### Variance reduction by causality

Using the full return for every action means an action at time $t$ is credited with rewards received before it, which it cannot have caused. Those terms have zero expected contribution: for $t'< t$, $\mathbb{E}[r_{t'+1}\nabla\log\pi(a_t\mid s_t)]=\mathbb{E}\big[r_{t'+1}\thinspace \mathbb{E}[\nabla\log\pi(a_t\mid s_t)\mid s_t,\text{past}]\big]=0$, since at fixed $s_t$ the mean score is $\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)=\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=\nabla_\theta 1=0$. Removing the past rewards gives the reward-to-go form,

```math
\nabla_\theta J=\mathbb{E}\Big[\sum_{t=0}^{T-1}\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace G_t\Big],\qquad G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1},
```

The expectation is unchanged by removing the past-reward terms. This commonly reduces variance, although a universal variance ordering would require additional covariance assumptions. The outer $\gamma^t$ is part of the stated discounted objective. Dropping it gives a generally biased update field; there need not be another scalar objective whose gradient it equals.

A two-decision example makes this distinction precise. Let a first Bernoulli action with probability $p$ determine whether a second decision is reached. Its immediate reward is zero. At the second decision, an action with probability $q$ earns reward one on success. With independent policy logits $u,v$, the true discounted objective is $J=\gamma pq$. Write $p'=p(1-p)$ and $q'=q(1-q)$. Its gradient is $(\gamma p'q,\gamma pq')$. Removing only the outer discount produces $(\gamma p'q,pq')$. The mixed derivatives of this field are $\gamma p'q'$ and $p'q'$, unequal when $\gamma\ne1$ in the interior. A continuously differentiable scalar potential would have equal mixed partials, so this field is generally nonconservative. A learning-rate adjustment cannot fix both coordinates at once. A deliberately defined undiscounted objective or state-sampling surrogate requires its own derivation.

```python
import math
import numpy as np

def p29_two_decision_objective(u, v, discount=.5):
    p, q = 1/(1+math.exp(-u)), 1/(1+math.exp(-v))
    return discount*p*q

p29_h = 1e-5
p29_finite_difference = np.array([
    (p29_two_decision_objective(p29_h, 0)-p29_two_decision_objective(-p29_h, 0))/(2*p29_h),
    (p29_two_decision_objective(0, p29_h)-p29_two_decision_objective(0, -p29_h))/(2*p29_h)])
assert np.allclose(p29_finite_difference, [.0625, .0625], rtol=1e-8)
p29_mixed_partial_first = .5*.25*.25
p29_mixed_partial_second = .25*.25
assert p29_mixed_partial_first != p29_mixed_partial_second
assert not np.allclose([.0625, .125], p29_finite_difference)
p29_advantage_weighted = np.zeros(2)
p29_advantage_unweighted = np.zeros(2)
for p29_a0 in [0, 1]:
    for p29_a1 in [0, 1]:
        p29_probability = .25
        p29_score0, p29_score1 = p29_a0-.5, p29_a1-.5
        p29_advantage0 = .5*.5*p29_a0-.5*.5*.5
        p29_advantage1 = p29_a1-.5
        p29_advantage_weighted += p29_probability*np.array([
            p29_score0*p29_advantage0, .5*p29_a0*p29_score1*p29_advantage1])
        p29_advantage_unweighted += p29_probability*np.array([
            p29_score0*p29_advantage0, p29_a0*p29_score1*p29_advantage1])
assert np.allclose(p29_advantage_weighted, p29_finite_difference, rtol=1e-8)
assert np.allclose(p29_advantage_unweighted, [.0625, .125])
print('Discounted objective and nonconservative dropped-discount counterexample: pass')
```

### Baselines

For any function $b(s_t)$ that does not depend on the action,

```math
\mathbb{E}_{a_t\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace b(s_t)\big]=b(s_t)\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)=b(s_t)\nabla_\theta\sum_a\pi_\theta(a\mid s_t)=0,
```

so subtracting $b(s_t)$ from $G_t$ leaves the gradient unbiased while potentially reducing its variance substantially; this is a control variate (Chapter 3). The natural choice is $b(s)=V^\pi(s)$, giving the advantage form

```math
\nabla_\theta J=\mathbb{E}\Big[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace A^\pi(s_t,a_t)\Big].
```

The intuition is clear: with raw returns in a task where all returns are positive, every sampled action is reinforced, just some more than others, and the gradient must rely on differences in magnitude; with advantages, better-than-average actions are reinforced and worse-than-average ones suppressed. The baseline must not depend on the action, and its gradient must not flow into the policy: in code, the advantage is computed from detached value estimates. Normalizing advantages within a batch (subtracting the mean and dividing by the standard deviation) is a further heuristic that stabilizes the step size across tasks and training phases; it slightly changes the gradient, but is standard.

### Why policy gradients have high variance

The estimator multiplies a policy score by a return that contains many random rewards. A reward at the end of a 1,000-step episode contributes to the update for all 1,000 actions, so the estimator may need many trajectories to resolve which choices mattered. For categorical logits, the expected squared score norm is $\mathbb E\Vert e_a-\pi\Vert_2^2=1-\sum_a\pi(a)^2$. It decreases as the policy concentrates, although a rare action can still yield a large score. Multiplying all rewards by 100 scales the raw policy-gradient estimate by 100. Reward or advantage normalization changes the update scale and should be specified when comparing runs.

### Policy parameterizations

**Categorical policies** for discrete actions output logits $z$ and $\pi=\mathrm{softmax}(z)$. The gradient of the log-probability of the chosen action $a$ with respect to the logits is $e_a-\pi$ (Chapter 2), so an update with positive advantage raises the chosen action's logit and lowers the others in proportion to their probabilities. Invalid actions are masked by setting their logits to $-\infty$.

**Gaussian policies** for continuous actions output a mean $\mu_\theta(s)$ and a standard deviation $\sigma$, either a state-independent learned vector or a network output (via softplus or $\exp$ of a clamped log-std). For a diagonal Gaussian,

```math
\log\pi(a\mid s)=-\sum_j\Big[\frac{(a_j-\mu_j)^2}{2\sigma_j^2}+\log\sigma_j+\frac12\log2\pi\Big],
```

with gradients $\frac{a_j-\mu_j}{\sigma_j^2}$ for the mean and $\frac{(a_j-\mu_j)^2-\sigma_j^2}{\sigma_j^3}$ for the standard deviation. A variance that shrinks too fast stops exploration (and makes the log-probabilities of slightly different actions extreme); a variance that stays too large makes actions noisy.

**Bounded actions.** An actuator may require values in $[-1,1]$. If the policy samples a Gaussian latent action $u$ and the environment executes $\mathrm{clip}(u,-1,1)$, REINFORCE can use the stored latent sample and its Gaussian score. This differentiates the expected reward of the composite sampling-and-clipping process. If the calculation uses the executed action instead, the distribution has atoms at the bounds, whose log-probabilities are logs of Gaussian tail masses. The Gaussian log-density evaluated at a bound is different. [Fujita and Maeda (2018)](https://proceedings.mlr.press/v80/fujita18a.html) derive both estimators. Another option is a tanh-squashed Gaussian, which has a continuous density on the open interval. With $a=\tanh(u)$, $u\sim\mathcal{N}(\mu,\sigma^2)$, use the change-of-variables correction,

```math
\log\pi(a\mid s)=\log\mathcal{N}(u;\mu,\sigma^2)-\sum_j\log\big(1-\tanh^2(u_j)\big),
```

The sum is over action coordinates. It converts the Gaussian density of the stored vector $u$ to the density of the executed vector $a$. If the action range is rescaled by a positive factor in each coordinate, also subtract the log of each scale factor.

**Practice.** In PPO, the old and new Gaussian policies both execute $a=1+2\tanh u$. The old latent policy has mean 0, the new one has mean $0.5$, and both have variance one. The rollout stored $u=0.5$. What is the probability ratio for this action?

**Solution.** Both policies use the same fixed invertible map. At the same stored $u$, both subtract the same $\log[2(1-\tanh^2u)]$ from their latent log-density, so that term cancels when subtracting the old log-density from the new one. The Gaussian normalizers also cancel. The log ratio is $-\tfrac12(0.5-0.5)^2+\tfrac12(0.5-0)^2=0.125$, giving $e^{0.125}\approx1.133$. The Jacobian still matters for absolute action densities or entropy. Clipping instead of squashing creates atoms at the bounds, so this invertible-map calculation does not apply to the executed clipped action.

**Why stochastic policies.** In fully observed MDPs an optimal deterministic policy exists, but stochastic policies are needed for exploration during learning, are optimal in some partially observable problems (where aliased states require randomization) and in games (rock-paper-scissors), and make the objective smooth in the parameters. Deterministic policy gradients for continuous actions exist as a separate theorem (Chapter 30).

### Behavioural cloning as a special case

If all advantages were 1 and actions came from an expert, the policy-gradient update would be the maximum-likelihood update of behavioural cloning, $\nabla\sum_t\log\pi(a_t^{\text{expert}}\mid s_t)$. Policy gradient is weighted maximum likelihood on the agent's own samples, with weights given by advantages.

## Actor-critic methods

### The critic

An actor-critic method learns a value function (the critic) alongside the policy (the actor) and uses it to estimate advantages. The critic is trained by regression onto return targets (Monte Carlo, $n$-step, or $\lambda$-returns), a semi-gradient TD method (Chapter 27); the actor is trained with the policy gradient using the critic's advantage estimates. The two updates have different objectives and are usually computed with separate loss terms (and sometimes separate networks, since sharing a trunk lets the value loss's gradients interfere with the policy's).

The simplest estimate uses the one-step TD error, $\hat A_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)$: low variance but biased by the critic's errors. Monte Carlo advantages $G_t-V(s_t)$ are unbiased (given an action-independent baseline) but noisy. GAE interpolates (Chapter 27):

```math
\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l},\qquad\delta_t=r_{t+1}+\gamma(1-d_{t+1})V(s_{t+1})-V(s_t).
```

Lower $\lambda$ relies more on the critic (less variance, more bias); higher $\lambda$ relies more on sampled rewards. The critic does not need to be perfect: for the policy gradient, the sign and relative ordering of advantages matter more than their absolute calibration, and the baseline leaves the estimator unbiased regardless of its quality (for $\lambda=1$). But a poor critic gives high-variance or biased advantages, so critic quality still determines learning speed. Explained variance, $1-\mathrm{Var}(\hat G-V)/\mathrm{Var}(\hat G)$ on the returns of a batch, measures how much of the return variation the critic predicts; values near zero or negative indicate a useless critic.

**Rollout-boundary bugs** are severe and silent. When a rollout of fixed length ends mid-episode, the last state's value must be used to bootstrap; when an episode terminates inside a rollout, the recursion must reset; when an episode is truncated by a time limit, the next state's value must still be used. Mixing these up corrupts advantages for every step near a boundary. With several parallel environments, GAE is computed per environment along its own time axis.

### A2C and A3C

A3C (Mnih et al., 2016) ran many actors asynchronously, each computing gradients on its own short rollouts and applying them to shared parameters, which decorrelated data without replay. A2C is its synchronous variant: many environments step in parallel, one batched update is computed from all of their rollouts. Actor-critic methods are on-policy: the advantages are valid for the policy that collected the data, so they do not use replay buffers by default. Data efficiency is low, and each batch of experience is used once (or a few times, in PPO).

## Trust regions

### Why step size is hard for policies

A policy-gradient step that is reasonable in parameter space can change the policy drastically: a small change in the logits of a peaked distribution can move most of its probability mass, and the next batch is then collected by a very different policy, possibly a much worse one, from which recovery is slow, because the data come from the bad policy. In supervised learning, a bad step is corrected by the next batch; in RL, a bad step changes the data. This is the motivation for constraining how far the policy moves per update, measured not in parameters but in the change of the action distribution.

### Natural policy gradient

Measuring the step by the KL divergence between old and new policies, averaged over states visited, and using its second-order expansion $\bar D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\theta+\delta})\approx\frac12\delta^\top F\delta$ with the Fisher information matrix $F=\mathbb{E}[\nabla\log\pi\nabla\log\pi^\top]$ (Chapter 3), the steepest-ascent direction under a KL budget $\epsilon$ is

```math
\max_\delta g^\top\delta\ \ \text{s.t.}\ \ \tfrac12\delta^\top F\delta\le\epsilon\quad\Longrightarrow\quad\delta=\sqrt{\frac{2\epsilon}{g^\top F^{-1}g}}\thinspace F^{-1}g,
```

by the Lagrangian conditions $g=\lambda F\delta$ (Chapter 5). The natural gradient $F^{-1}g$ is invariant to how the policy is parameterized: two parameterizations that represent the same family of policies give the same update in policy space (Kakade, 2002). The Fisher appears because KL divergence is the natural notion of distance between distributions.

### TRPO

Trust region policy optimization (Schulman et al., 2015) maximizes a surrogate objective subject to a KL constraint. The surrogate uses importance sampling to evaluate a new policy with data from the old one:

```math
L_{\theta_{\text{old}}}(\theta)=\mathbb{E}_{s,a\sim\pi_{\theta_{\text{old}}}}\Big[\frac{\pi_\theta(a\mid s)}{\pi_{\theta_{\text{old}}}(a\mid s)}\hat A(s,a)\Big],\qquad\text{s.t.}\ \ \mathbb{E}_s\big[D_{\mathrm{KL}}(\pi_{\theta_{\text{old}}}(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))\big]\le\epsilon.
```

The surrogate reweights actions but not states: it uses the old policy's state distribution, which is accurate only when the policies are close. Kakade and Langford (2002) and Schulman et al. bounded the true improvement by the surrogate minus a penalty proportional to the maximum KL divergence, so improving the surrogate within a small trust region guarantees improvement of the true objective. TRPO solves the constrained problem approximately: conjugate gradient with Fisher-vector products (never forming $F$) finds the natural-gradient direction, and a backtracking line search ensures that the KL constraint holds and the surrogate improves. It is reliable but complex to implement and awkward with architectures that share parameters between policy and value.

## Proximal policy optimization

### The clipped objective

PPO (Schulman et al., 2017) replaces the constraint with a simpler objective that removes the incentive to move the ratio $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$ far from 1:

```math
L^{\text{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big],
```

with $\epsilon$ typically 0.1 to 0.2. Consider the two signs of the advantage. If $\hat A_t>0$, the objective increases with $r_t$ until $r_t=1+\epsilon$ and is flat beyond it: there is no further reward for making a good action even more probable. If $\hat A_t<0$, the objective increases as $r_t$ decreases until $r_t=1-\epsilon$, and is flat below. The min makes the objective a pessimistic lower bound on the unclipped surrogate: when the ratio has moved in the direction that hurts (for example, $r_t>1+\epsilon$ for a negative advantage), the unclipped term is used and its gradient pushes back. The clip is therefore asymmetric in terms of the advantage sign: it caps gains, not losses.

**What PPO does not guarantee.** The ratio is not hard-bounded: clipping removes the gradient that pushes it further, but other samples' gradients, shared parameters, and multiple epochs can still move a clipped sample's ratio far outside the range, especially for rare actions, whose ratios can become very large because their old probabilities are small. PPO also does not enforce a KL trust region; in practice the KL divergence between consecutive policies is monitored, and updates are stopped early if it exceeds a target (KL early stopping), or an adaptive KL penalty is added instead of clipping. Engstrom et al. (2020) found that many of PPO's gains come from implementation details (value clipping, reward scaling, orthogonal initialization, learning-rate annealing, observation normalization) as much as from the clipped objective.

### The full algorithm

1. Collect a rollout of $T$ steps from each of $N$ parallel environments with the current policy, under `torch.no_grad()`, storing states, actions, rewards, done flags, old log-probabilities, and value estimates.
2. Compute advantages with GAE and return targets $\hat G_t=\hat A_t+V_{\text{old}}(s_t)$, then freeze them: advantages are not recomputed during the update epochs.
3. For $K$ epochs (typically 3 to 10), shuffle the $NT$ samples into minibatches and minimize

```math
\mathcal{L}=-L^{\text{CLIP}}+c_v\thinspace \mathcal{L}_V-c_e\thinspace \mathbb{E}_t\big[\mathcal{H}(\pi_\theta(\cdot\mid s_t))\big],
```

with the value loss $`\mathcal{L}_V=(V_\theta(s_t)-\hat G_t)^2`$, sometimes clipped around the old value estimate as $\max\big((V_\theta-\hat G)^2,(V_{\text{old}}+\mathrm{clip}(V_\theta-V_{\text{old}},-\epsilon,\epsilon)-\hat G)^2\big)$, a heuristic without the theoretical motivation of the policy clip, and an entropy bonus that discourages premature collapse of the policy's randomness.
4. Repeat with the updated policy.

The ratio is computed as $\exp(\log\pi_\theta-\log\pi_{\text{old}})$ for numerical stability, never as a quotient of probabilities. The old log-probabilities must stay fixed throughout the epochs; recomputing them with the current parameters would make every ratio 1 and turn PPO into a vanilla policy gradient applied repeatedly to the same data.

**Diagnostics.** A common KL estimate uses the sample average of $(r-1)-\log r$, where $r$ is the new policy density divided by the recorded old density. Each contribution is nonnegative because $\log r\le r-1$. Under the old policy, $-\mathbb E_{\rm old}\log r$ is the old-to-new KL divergence. The extra term has expectation zero if the new policy puts all its probability on actions that had positive old probability, since summing or integrating $r$ against the old distribution gives 1. Also require finite KL. For example, take old probabilities $(1,0)$ and new probabilities $(1/2,1/2)$. The estimate always reads $\log 2-1/2$, while the KL is $\log 2$. If an action mask changed, first check which distribution collected each row. More samples cannot repair a support mismatch.

Track KL alongside the fraction of samples with ratios outside $[1-\epsilon,1+\epsilon]$, the policy's entropy, and critic error against the same target convention. Low value loss can occur when almost every return in the batch is similar. Inspect whether predictions explain the remaining variation. In a distributed rollout, store the old action log-probability at collection time and include the policy version. Update lag describes version age. KL describes how much the action distribution changed. Equal lag can give quite different KL values.

**Hyperparameter structure.** More environments with shorter rollouts give more diverse, less correlated data per update; longer rollouts reduce bootstrapping bias at truncation boundaries. Larger minibatches reduce gradient noise; more epochs extract more from each batch but drift further from the data-collecting policy. PPO is not i.i.d. supervised learning: the samples within a batch are correlated along trajectories, and the state distribution shifts each iteration.

**Recurrent policies and action masks.** Recurrent PPO stores hidden states at rollout time and processes minibatches as contiguous sequences, or recomputes hidden states, to keep them consistent with the old log-probabilities. Masked actions must use the same mask when computing new and old log-probabilities.

### PPO for language models

In RLHF (Chapter 35), the policy is a language model, each generated token is an action, the state is the prompt plus the tokens so far, and the reward usually arrives once at the end from a reward model, minus a per-token KL penalty to a reference model. The ratio for token $t$ is $\exp(\log\pi_\theta(y_t\mid x,y_{< t})-\log\pi_{\text{old}}(y_t\mid x,y_{< t}))$, computed from the logits of a forward pass over the whole sequence. A value head on the policy (or a separate critic model) estimates per-token values, and GAE propagates the final reward back across tokens. Exact per-token KL to the reference requires the full vocabulary distribution at each position; sampled estimates of the log-ratio are common and noisy. Memory is a central problem: PPO for LLMs holds the policy, a reference model, a reward model, and a critic, four large networks, and alternates generation (inference-like, memory-bound) with training (compute-bound), which is why distributed RLHF systems separate these phases and why critic-free methods such as GRPO (Chapter 36) became popular.

### Distributed PPO

Synchronous distributed PPO runs actors in parallel to collect a batch with one policy version, then updates. Rollouts must use a consistent policy version, since the stored old log-probabilities must match the policy that sampled the actions; asynchronous variants introduce policy lag and need importance corrections (IMPALA's V-trace). Stragglers, actors with slow environments, delay synchronous updates. At LLM scale, generation dominates the time, and inference engines with continuous batching generate rollouts while the trainer holds training-format weights, so weights must be transferred between engines after each update (Chapter 43).

## Follow the distribution through the policy-gradient derivation

### Which terms disappear, and why

For a finite-horizon trajectory $\tau=(s_0,a_0,\dots,s_H)$, write

```math
p_\theta(\tau)=p(s_0)\prod_{t=0}^{H-1}
\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t).
```

If the environment dynamics and initial-state law do not depend on $\theta$, differentiating the log density leaves only $\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$. Multiplying by return and integrating gives the score-function gradient. Rewards earned before action $a_t$ can be removed from that action's term because, conditional on its history, the score has mean zero. Formally, $\sum_a\pi_\theta(a\mid s)\nabla\log\pi_\theta(a\mid s)=\nabla\sum_a\pi_\theta(a\mid s)=0$. This same identity removes any baseline measurable before the sampled action. The baseline may depend on the state and time; an action-dependent baseline requires an additional correction in general.

If a critic shares parameters with the policy, detach the baseline when forming this estimator. Differentiating through the baseline creates terms that were not in the score-function identity. The critic can still receive gradients from its own regression loss. Similarly, rewards supplied by a parameter-dependent differentiable model need either to be treated as fixed in a defined policy objective or to contribute their own derivative; the usual theorem does not silently include them.

### A correct baseline can be a poor variance choice

For vector score $g=\nabla\log\pi(a\mid s)$, minimizing the trace of the gradient covariance over a scalar state baseline gives

```math
b^\ast(s)=\frac{\mathbb{E}[\Vert g\Vert ^2G\mid s]}
{\mathbb{E}[\Vert g\Vert ^2\mid s]}.
```

This follows by differentiating $\mathbb{E}[\Vert g\Vert ^2(G-b)^2\mid s]$ in $b$. A separate baseline for each gradient coordinate instead uses that coordinate's squared score. The value function $V(s)=\mathbb{E}[G\mid s]$ is the optimal predictor of return under ordinary squared error; it is not generally the exact minimizer of policy-gradient variance because that objective weights errors by score magnitude. A shared scalar baseline is often preferable computationally, but state the approximation rather than calling it universally optimal.

### GAE, bootstrapping, and the end of an episode

Define $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$. Generalized advantage estimation is

```math
\hat A_t=\sum_{l=0}^{H-t-1}(\gamma\lambda)^l\delta_{t+l}.
```

At $\lambda=1$, the terms telescope to the discounted observed return plus a terminal bootstrap minus $V(s_t)$. At $\lambda=0$, the estimate uses one TD residual and leans heavily on the critic. With an exact value function and appropriate sampling, TD-based estimates have the desired conditional expectation; an inaccurate critic introduces bias, especially at shorter trace lengths. Increasing $\lambda$ usually reduces that dependence at the cost of sampling variance.

A true terminal state has no future reward and receives zero bootstrap. A rollout cut off by a time limit in a continuing task usually needs a bootstrap from its final state. A vectorized environment may already have reset the observation; bootstrapping from that reset state joins two different trajectories. Distinguish termination, truncation, and padding in both the return calculation and the loss mask. These are statistical assumptions expressed as boolean tensors.

### PPO clipping is a local surrogate, not a hard trust region

For ratio $r=\pi_\theta(a\mid s)/\pi_{\mathrm{old}}(a\mid s)$ and fixed advantage $A$, PPO maximizes $\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A)$. When $A>0$, the term is flat above $1+\epsilon$ but remains active below it. When $A<0$, it is flat below $1-\epsilon$ but remains active above it. This asymmetry prevents the optimizer from receiving extra benefit for moving that sampled action too far in the favorable direction. It does not constrain every action probability, every state, or the actual KL.

A shared parameter update can change unsampled actions and can move a clipped action further because other samples still supply gradients. The finite-sample average-KL constraint commonly used by TRPO is also a practical approximation to the worst-state control in its theoretical bound. Monitor actual approximate KL, clipping fraction, entropy, and value error; a nominal clipping epsilon is not a certificate of monotonic improvement. Reusing old trajectories for many epochs also changes the quality of the local approximation even though importance ratios are recomputed.

### Laboratory: clipping regions and a terminal bootstrap

```python
def policy_gradient_depth_checks():
    import numpy as np
    def objective(r, advantage, eps=0.2):
        return min(r*advantage, np.clip(r, 1-eps, 1+eps)*advantage)
    eps = 1e-6
    def derivative(r, advantage):
        return (objective(r+eps, advantage)-objective(r-eps, advantage))/(2*eps)
    assert np.isclose(derivative(1.4, 2), 0)
    assert np.isclose(derivative(0.6, 2), 2)
    assert np.isclose(derivative(0.6, -2), 0)
    assert np.isclose(derivative(1.4, -2), -2)
    rewards = np.array([1., 2., 3.])
    values = np.array([0.4, 0.5, 0.6, 0.7])
    gamma = 0.9
    delta = rewards+gamma*values[1:]-values[:-1]
    gae_one = sum(gamma**j*delta[j] for j in range(3))
    return_minus_value = sum(gamma**j*rewards[j] for j in range(3))
    return_minus_value += gamma**3*values[-1]-values[0]
    assert np.isclose(gae_one, return_minus_value)
    print("policy gradient depth: clipping signs and GAE telescoping passed")
policy_gradient_depth_checks()
```

## Theory in depth: the policy-gradient theorem, convergence and improvement bounds

The derivation above works with whole trajectories. Research interviews also expect the state-occupancy form of the theorem, the compatible-function-approximation result that links it to the natural gradient, what is known about whether gradient ascent on a non-concave objective finds the optimal policy and how fast, and the inequality behind trust regions. This section derives these and tests each on small MDPs where the exact gradient and values are computable. Laboratories use their own generators and names prefixed `t29_`.

### The policy-gradient theorem in occupancy form

Let $J(\theta)=\sum_s\mu(s)V^{\pi_\theta}(s)$ for an initial distribution $\mu$, and let $d^\pi_\mu(s)=(1-\gamma)\sum_t\gamma^t\Pr(s_t=s\mid s_0\sim\mu,\pi)$ be the normalized discounted occupancy of Chapter 27.

**Theorem (Sutton et al., 2000).** For a differentiable policy in a finite MDP,

```math
\nabla_\theta J(\theta)=\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d^\pi_\mu}\thinspace\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[\nabla_\theta\log\pi_\theta(a\mid s)\thinspace Q^\pi(s,a)\big].
```

*Proof.* Differentiate $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ and $Q^\pi(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')$, in which only $\pi$ and $V^\pi$ depend on $\theta$:

```math
\nabla V^\pi(s)=\sum_a\nabla\pi(a\mid s)\thinspace Q^\pi(s,a)+\gamma\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\nabla V^\pi(s').
```

This is a Bellman equation for the vector $\nabla V^\pi$ with "reward" $g(s)=\sum_a\nabla\pi(a\mid s)Q^\pi(s,a)$, so $\nabla V^\pi=\sum_t\gamma^tP_\pi^tg$. Averaging over $\mu$ gives $\nabla J=\sum_s\sum_t\gamma^t\Pr(s_t=s)\thinspace g(s)=\frac1{1-\gamma}\sum_sd^\pi_\mu(s)g(s)$, and $\nabla\pi=\pi\nabla\log\pi$ gives the stated form. $\square$

Two consequences are worth stating. The dynamics enter only through $d^\pi_\mu$, which is sampled, never differentiated. And the states must be weighted by the *discounted* occupancy. Most implementations average over all visited states with equal weight, which corresponds to the undiscounted visitation; the resulting update is not the gradient of $J$ and, as the dropped-discount counterexample above shows, need not be the gradient of any objective (Nota and Thomas, 2020, make this point in general; Thomas, 2014, for natural actor-critic). For a tabular softmax policy, $\partial\log\pi(a\mid s)/\partial\theta_{s,b}=\mathbf 1[a=b]-\pi(b\mid s)$, and the theorem reduces to

```math
\frac{\partial J}{\partial\theta_{s,a}}=\frac1{1-\gamma}\thinspace d^\pi_\mu(s)\thinspace\pi(a\mid s)\thinspace A^\pi(s,a).
```

The factor $\pi(a\mid s)$ is the source of the slow convergence discussed below: an action the policy almost never takes receives almost no gradient, however good it is.

### Compatible function approximation and the natural gradient

An actor-critic replaces $Q^\pi$ by a learned $f_w$. **Theorem (compatible features; Sutton et al., 2000; Konda and Tsitsiklis, 2000).** If $f_w(s,a)=w^\top\nabla_\theta\log\pi_\theta(a\mid s)$ and $w$ minimizes $\mathbb E_{d^\pi_\mu,\pi}[(Q^\pi(s,a)-f_w(s,a))^2]$, then replacing $Q^\pi$ by $f_w$ in the theorem leaves the gradient unchanged.

*Proof.* The first-order condition of the least-squares problem is $\mathbb E[(Q^\pi-f_w)\nabla\log\pi]=0$, which says exactly that the two gradient expressions agree. $\square$

The critic need not be accurate; its error only needs to be orthogonal to the score features. The minimizer is $w^\ast=F^{-1}\mathbb E[\nabla\log\pi\thinspace Q^\pi]$, where $F=\mathbb E_{d^\pi_\mu,\pi}[\nabla\log\pi\nabla\log\pi^\top]$ is the Fisher matrix, so $w^\ast=(1-\gamma)F^{-1}\nabla J$ is the natural gradient up to a constant (Kakade, 2002). Natural-gradient ascent therefore regresses the advantage onto the score features and steps along the regression weights. For a tabular softmax policy the score features span the advantage itself, $w^\ast$ equals $A^\pi$ up to a per-state constant, and the natural-gradient step $\theta\leftarrow\theta+\eta A^\pi/(1-\gamma)$ becomes the multiplicative update

```math
\pi_{t+1}(a\mid s)\propto\pi_t(a\mid s)\exp\big(\eta A^{\pi_t}(s,a)/(1-\gamma)\big),
```

which is mirror descent with the KL divergence as Bregman divergence, applied in every state, and the same closed form as the KL-regularized improvement step of SAC and RLHF (Chapters 30 and 36). The factor $\pi(a\mid s)$ has disappeared: the natural gradient moves probability toward good actions at a rate independent of how improbable they are.

The laboratory checks the three identities on a random 5-state, 3-action MDP with a random softmax policy: the occupancy-form gradient matches central finite differences to $3.2\times10^{-9}$, the gradient computed with the compatible least-squares fit in place of $Q$ matches to the same accuracy, and the regression weights, centred per state, equal the advantages to $2.1\times10^{-15}$.

```python
# The policy-gradient theorem in occupancy form, compatible features, and the natural gradient as the advantage.
import numpy as np
def t29_pg_theorem_checks():
    r = np.random.default_rng(2901); S, A, g = 5, 3, 0.9
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A)); mu = r.dirichlet(np.ones(S))
    def policy(th): z = np.exp(th - th.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
    def J(th):
        pi = policy(th); Pp = np.einsum('sa,sat->st', pi, P); V = np.linalg.solve(np.eye(S) - g * Pp, (pi * R).sum(1))
        return mu @ V, V, R + g * P @ V, Pp
    th = r.normal(size=(S, A)); J0, V, Q, Pp = J(th); pi = policy(th)
    d = (1 - g) * mu @ np.linalg.inv(np.eye(S) - g * Pp)              # normalised discounted occupancy
    Adv = Q - V[:, None]
    grad_thm = d[:, None] * pi * Adv / (1 - g)                          # softmax: d/dtheta_sa = d(s) pi(a|s) A(s,a) / (1-g)
    fd = np.zeros_like(th); h = 1e-6
    for s in range(S):
        for a in range(A):
            e = np.zeros_like(th); e[s, a] = h; fd[s, a] = (J(th + e)[0] - J(th - e)[0]) / (2 * h)
    # Compatible features psi(s,a) = grad log pi(a|s); the d x pi weighted least-squares fit of Q in these features
    # gives w = F^+ E[psi Q], and w equals the advantage up to a per-state constant (here exactly, after centring).
    n = S * A; Psi = np.zeros((n, n)); wts = np.zeros(n); q = np.zeros(n)
    for s in range(S):
        for a in range(A):
            k = s * A + a; e = np.zeros((S, A)); e[s] = -pi[s]; e[s, a] += 1; Psi[k] = e.ravel(); wts[k] = d[s] * pi[s, a]; q[k] = Q[s, a]
    F = Psi.T @ (wts[:, None] * Psi); w = np.linalg.pinv(F) @ (Psi.T @ (wts * q))
    W = w.reshape(S, A); W_centred = W - (pi * W).sum(1, keepdims=True)
    grad_compat = (Psi.T @ (wts * (Psi @ w))).reshape(S, A) / (1 - g)  # gradient with Q replaced by the compatible fit
    return np.abs(grad_thm - fd).max(), np.abs(grad_compat - fd).max(), np.abs(W_centred - Adv).max()
t29_e1, t29_e2, t29_e3 = t29_pg_theorem_checks()
print("occupancy-form gradient vs finite differences: %.1e; compatible-feature gradient: %.1e; natural-gradient direction minus advantage: %.1e" % (t29_e1, t29_e2, t29_e3))
assert max(t29_e1, t29_e2, t29_e3) < 1e-6
```

### Does policy gradient find the optimal policy?

$J$ is not concave in the policy parameters, even in the tabular case (Agarwal et al., 2021, give an example), so convergence to the global optimum needs an argument. The key is a **gradient-domination** inequality derived from the performance-difference lemma. For the direct parameterization $\theta_{s,a}=\pi(a\mid s)$,

```math
V^{\pi^\ast}(\rho)-V^\pi(\rho)\le\Big\Vert\frac{d^{\pi^\ast}_\rho}{d^\pi_\mu}\Big\Vert_\infty\max_{\bar\pi}\thinspace(\bar\pi-\pi)^\top\nabla_\pi V^\pi(\mu).
```

*Proof.* By the performance-difference lemma, $`V^{\pi^\ast}(\rho)-V^\pi(\rho)=\frac1{1-\gamma}\sum_sd^{\pi^\ast}_\rho(s)\sum_a\pi^\ast(a\mid s)A^\pi(s,a)\le\frac1{1-\gamma}\sum_sd^{\pi^\ast}_\rho(s)\max_aA^\pi(s,a)`$. Since $\max_aA^\pi(s,a)\ge0$, multiplying and dividing by $d^\pi_\mu(s)$ gives at most $`\frac1{1-\gamma}\Vert d^{\pi^\ast}_\rho/d^\pi_\mu\Vert_\infty\sum_sd^\pi_\mu(s)\max_aA^\pi(s,a)`$. Finally, $\partial V^\pi(\mu)/\partial\pi(a\mid s)=d^\pi_\mu(s)Q^\pi(s,a)/(1-\gamma)$, and $\sum_sd^\pi_\mu(s)\max_aA^\pi(s,a)=\max_{\bar\pi}\sum_sd^\pi_\mu(s)\sum_a(\bar\pi-\pi)(a\mid s)Q^\pi(s,a)=(1-\gamma)\max_{\bar\pi}(\bar\pi-\pi)^\top\nabla_\pi V^\pi(\mu)$. $\square$

The inequality says that a policy at which no feasible direction increases $V(\mu)$ is globally optimal, provided the *distribution-mismatch coefficient* $`\Vert d^{\pi^\ast}_\rho/d^\pi_\mu\Vert_\infty`$ is finite, which holds when the start distribution $\mu$ has full support, since $d^\pi_\mu\ge(1-\gamma)\mu$. There are no spurious local optima, but there can be very flat regions, and the exploration assumption is built into $\mu$.

Known rates, with exact gradients, are as follows (stated from the papers; only the abstracts were read for the rates). Softmax policy gradient converges at rate $O(1/t)$, with constants that depend on the initialization through the smallest probability of an optimal action (Mei et al., 2020). That dependence is real: Li et al. (2021) constructed MDPs with three actions on which softmax PG with step $\eta$ needs $\frac1\eta\vert S\vert^{2^{\Omega(1/(1-\gamma))}}$ iterations even from a benign initialization. Entropy regularization makes the regularized objective converge linearly (Mei et al., 2020; Cen et al., 2021 for entropy-regularized NPG). Natural policy gradient with the multiplicative update converges without regularization; Agarwal et al. (2021) give $V^\ast(\rho)-V^{(T)}(\rho)\le\frac{\log\vert A\vert}{\eta T}+\frac1{(1-\gamma)^2T}$ from the uniform initial policy, with no distribution-mismatch coefficient, and policy mirror descent with geometrically increasing steps converges linearly without regularization (Lan, 2022; Xiao, 2022). With sampled gradients, the same quantities reappear as estimation error, and the coverage of the sampling distribution, the analogue of the mismatch coefficient, governs the sample complexity.

The laboratory runs exact algorithms on a random 5-state, 3-action MDP with $\gamma=0.9$ and a uniform start distribution, counting iterations until $J^\ast-J<10^{-3}$. From the uniform policy, softmax PG with step 1 needs 3,355 iterations, PG on the entropy-regularized objective ($\tau=0.01$) 4,947, and NPG with $\eta=0.1$ only 65. From an adversarial start, in which every optimal action has logit $-6$ (probability about 0.1 percent), softmax PG sits on a plateau: its gap is $2.70$, $2.68$ and $2.68$ after 100, 1,000 and 10,000 iterations, and only begins to fall afterwards ($1.65$ at 20,000). Entropy regularization leaves the plateau earlier ($1.65$ at 10,000, $1.38$ at 20,000), and NPG reaches the target in 150 iterations, its gap already $0.0238$ after 100.

```python
# Exact policy gradient, entropy-regularised policy gradient and natural policy gradient on a small MDP,
# from a uniform and from an adversarial initialisation.
import numpy as np
def t29_convergence_checks():
    r = np.random.default_rng(2902); S, A, g = 5, 3, 0.9
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A)); mu = np.full(S, 1 / S)
    def policy(th): z = np.exp(th - th.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
    def evaluate(pi, tau=0.0):                                         # entropy-regularised values (tau = 0: ordinary)
        Pp = np.einsum('sa,sat->st', pi, P); ent = -(pi * np.log(pi + 1e-300)).sum(1)
        V = np.linalg.solve(np.eye(S) - g * Pp, (pi * R).sum(1) + tau * ent)
        return V, R + g * P @ V, Pp
    Qs = np.zeros((S, A))
    for _ in range(2000): Qs = R + g * P @ Qs.max(1)
    Jstar = mu @ Qs.max(1); astar = Qs.argmax(1)
    def run(method, init, eta, iters=20000, tau=0.0):
        th = np.zeros((S, A)); gaps = []
        if init == "adversarial": th[np.arange(S), astar] = -6.0          # optimal actions start with probability ~ 0.1%
        for t in range(1, iters + 1):
            pi = policy(th); V, Q, Pp = evaluate(pi, tau)
            gap = Jstar - mu @ evaluate(pi)[0]
            if t in (100, 1000, 10000, 20000): gaps.append(gap)
            if gap < 1e-3: return t, gaps
            if method == "npg": th = th + eta * (Q - V[:, None]) / (1 - g)   # pi <- pi exp(eta A / (1-g)) / Z
            else:
                d = (1 - g) * mu @ np.linalg.inv(np.eye(S) - g * Pp)
                Adv = Q - tau * np.log(pi + 1e-300) - V[:, None]          # soft advantage when tau > 0
                th = th + eta * d[:, None] * pi * Adv / (1 - g)
        return None, gaps
    res = {}
    for init in ("uniform", "adversarial"):
        res[init] = {"PG": run("pg", init, 1.0), "PG + entropy 0.01": run("pg", init, 1.0, tau=0.01), "NPG": run("npg", init, 0.1)}
    return res
for init, rr in t29_convergence_checks().items():
    print("%-11s init: iterations to reach J* - J < 1e-3: %s" % (init, ", ".join("%s %s" % (k, v[0] if v[0] else "> 20000") for k, v in rr.items())))
    print("            gap J* - J after 100 / 1,000 / 10,000 / 20,000 iterations: %s" % "; ".join("%s %s" % (k, " / ".join("%.3g" % x for x in v[1])) for k, v in rr.items()))
```

### The improvement bound behind TRPO

The trust-region methods rest on an inequality that the earlier section cites. Let $\bar A(s)=\mathbb E_{a\sim\pi'(\cdot\mid s)}A^\pi(s,a)$, $\varepsilon=\max_s\vert\bar A(s)\vert$, and $\mathrm{TV}(s)=\frac12\Vert\pi'(\cdot\mid s)-\pi(\cdot\mid s)\Vert_1$.

**Lemma (occupancy shift).** $`\Vert d^{\pi'}_\mu-d^\pi_\mu\Vert_1\le\frac{2\gamma}{1-\gamma}\mathbb E_{s\sim d^\pi_\mu}[\mathrm{TV}(s)]`$.

*Proof.* With $G=(I-\gamma P_\pi)^{-1}$ and $G'$ likewise, the resolvent identity gives $G'-G=\gamma G(P_{\pi'}-P_\pi)G'$, so the row vectors satisfy $d'-d=\gamma\thinspace d^\top(P_{\pi'}-P_\pi)G'$. Each row of $G'$ sums to $1/(1-\gamma)$ with nonnegative entries, so $\Vert x^\top G'\Vert_1\le\Vert x\Vert_1/(1-\gamma)$, and $\Vert d^\top(P_{\pi'}-P_\pi)\Vert_1\le\sum_sd(s)\Vert P_{\pi'}(s,\cdot)-P_\pi(s,\cdot)\Vert_1\le\sum_sd(s)\thinspace2\mathrm{TV}(s)$. $\square$

**Theorem (Achiam et al., 2017).**

```math
J(\pi')-J(\pi)\ge\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d^\pi_\mu}\big[\bar A(s)\big]-\frac{2\gamma\varepsilon}{(1-\gamma)^2}\thinspace\mathbb E_{s\sim d^\pi_\mu}\big[\mathrm{TV}(s)\big].
```

*Proof.* The performance-difference lemma gives $J(\pi')-J(\pi)=\frac1{1-\gamma}\sum_sd'(s)\bar A(s)=\frac1{1-\gamma}\big[\sum_sd(s)\bar A(s)+\sum_s(d'-d)(s)\bar A(s)\big]$; bound the second sum by $\Vert d'-d\Vert_1\varepsilon$ and apply the lemma. $\square$

The first term is the surrogate that TRPO and PPO optimize, which reweights actions but keeps the old state distribution. The penalty depends on the *average* total variation under the old policy's states, which by Pinsker's and Jensen's inequalities satisfies $\mathbb E[\mathrm{TV}]\le\sqrt{\frac12\mathbb E[D_{\mathrm{KL}}]}$; this is the justification for an average-KL constraint. Kakade and Langford's conservative policy iteration (2002) used the special case of mixture policies $\pi'=(1-\alpha)\pi+\alpha\pi''$, for which $\mathrm{TV}\le\alpha$ and the improvement is at least the surrogate minus a term of order $\alpha^2\gamma/(1-\gamma)^2$; Schulman et al. (2015) stated a version with the maximum over states of the divergence. A policy that maximizes the bound improves $J$ monotonically, but the bound is loose: its penalty scales with $(1-\gamma)^{-2}$, so with realistic discounts only tiny steps are certified, which is why TRPO uses a fixed KL radius rather than the theoretical penalty.

The laboratory draws 2,000 pairs on a random 8-state, 3-action MDP with $\gamma=0.9$, each pair mixing a random policy with another at a weight between $10^{-3}$ and 1. Neither the theorem nor the occupancy lemma is violated in any pair. For mixing weights below 0.01 the surrogate matches the true change to a median relative error of $0.0005$; above 0.3 the relative error is $0.098$, and the bound is negative for all those pairs while the true change is negative for only 54 percent of them: the certificate is valid but vacuous for large steps.

```python
# The improvement bound behind TRPO and CPO: true improvement >= surrogate - (2 g eps / (1-g)^2) E_d[TV].
import numpy as np
def t29_improvement_bound_checks():
    r = np.random.default_rng(2903); S, A, g = 8, 3, 0.9
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A)); mu = r.dirichlet(np.ones(S))
    def evaluate(pi):
        Pp = np.einsum('sa,sat->st', pi, P); V = np.linalg.solve(np.eye(S) - g * Pp, (pi * R).sum(1))
        return V, R + g * P @ V, (1 - g) * mu @ np.linalg.inv(np.eye(S) - g * Pp)
    rows = []; violations = 0
    for trial in range(2000):
        pi = r.dirichlet(np.ones(A), size=S); other = r.dirichlet(np.ones(A) * 0.3, size=S)
        alpha = 10 ** r.uniform(-3, 0)
        new = (1 - alpha) * pi + alpha * other
        V, Q, d = evaluate(pi); Vn, _, dn = evaluate(new)
        Abar = (new * (Q - V[:, None])).sum(1)                          # E_{a ~ pi'} A^pi(s, a)
        true = mu @ Vn - mu @ V
        surrogate = d @ Abar / (1 - g)
        eps = np.abs(Abar).max(); tv = 0.5 * np.abs(new - pi).sum(1)
        bound = surrogate - 2 * g * eps / (1 - g) ** 2 * (d @ tv)
        occ_gap = np.abs(dn - d).sum(); occ_bound = 2 * g / (1 - g) * (d @ tv)
        violations += (true < bound - 1e-12) + (occ_gap > occ_bound + 1e-12)
        rows.append((alpha, true, surrogate, bound))
    rows = np.array(rows)
    small = rows[rows[:, 0] < 0.01]; large = rows[rows[:, 0] > 0.3]
    rel = lambda x: np.median(np.abs(x[:, 1] - x[:, 2]) / np.abs(x[:, 1]))
    return violations, rel(small), rel(large), np.mean(large[:, 3] < 0), np.mean(large[:, 1] < 0)
t29_viol, t29_rs, t29_rl, t29_neg_bound, t29_neg_true = t29_improvement_bound_checks()
print("violations of the improvement bound or the occupancy bound in 2,000 random policy pairs: %d" % t29_viol)
print("median |true - surrogate| / |true|: mixing weight < 0.01: %.4f; > 0.3: %.3f" % (t29_rs, t29_rl))
print("for mixing weight > 0.3, the bound is negative in %.0f%% of pairs and the true change in %.0f%%" % (100 * t29_neg_bound, 100 * t29_neg_true))
assert t29_viol == 0
```

### Two-timescale actor-critic and action-dependent baselines

Actor-critic methods update two sets of parameters at once. Konda and Tsitsiklis (2000) proved convergence of linear actor-critic with compatible features under two timescales: steps $\beta_t$ for the critic and $\alpha_t$ for the actor with $\alpha_t/\beta_t\to0$, so that from the actor's slow point of view the critic has always converged to the TD fixed point of the current policy (the general two-timescale stochastic-approximation theorem is due to Borkar, 1997). The practical counterpart is training the critic with a larger learning rate or more steps than the actor; when the critic lags, the actor follows a biased gradient.

Baselines that depend on the action, $b(s,a)$, reduce variance further in principle, but $\mathbb E_{a\sim\pi}[\nabla\log\pi(a\mid s)b(s,a)]=\nabla_\theta\mathbb E_{a\sim\pi}[b(s,a)]$ (with $b$ held fixed) is not zero, so an unbiased estimator must add this term back, computed analytically or by reparameterization (Q-Prop, Stein control variates). Tucker et al. (2018) decomposed the variance of such estimators on standard benchmarks and found that the state-action-dependent baselines did not reduce variance relative to a state-dependent one; the gains reported earlier came from implementation differences (abstract read). The lesson generalizes: the dominant variance in long-horizon policy gradients usually comes from the return, not from the action at the current step, so better critics (lower $\lambda$ in GAE, better value targets) matter more than more elaborate control variates.

### What is known about PPO

PPO is used far more than it is understood. Wang et al. (2019) showed that its clip neither bounds the likelihood ratio nor enforces a trust region, and proposed a rollback variant whose trigger is a trust-region condition. Ilyas et al. (2020) measured that in deep policy-gradient runs the surrogate objective does not match the true reward landscape, learned value functions fit the true values poorly, and gradient estimates correlate weakly with the true gradient at the batch sizes used. Huang et al. (2023) proved global convergence for a variant of PPO-Clip, with an $O(1/\sqrt T)$ min-iterate rate under neural function approximation, by relating the clipped objective to a hinge loss and using entropic mirror descent in the tabular case. Simple Policy Optimization (Xie et al., 2024) modifies the policy loss so that the ratio is constrained within the trust region more effectively than by clipping. All four results are from the papers' abstracts. A useful reading for interviews is that PPO is an approximate policy-mirror-descent step: the KL-penalized variant is exactly a proximal step in the KL geometry on the sampled states, and clipping is a cheap, imperfect substitute for that proximity term. Critic-free variants used for language models (GRPO, RLOO, DAPO, GSPO) change the advantage estimator and the ratio's granularity, and are treated in Chapter 36 and Chapter 152.

The laboratory shows the first of these points. A log-linear policy with eight shared features on a contextual bandit of 200 contexts and five actions is updated from one batch of 512 samples for 20 epochs of eight minibatches, with $\epsilon=0.2$. With the clip, the fraction of samples whose ratio lies outside $[0.8,1.2]$ grows from $0.260$ after one epoch to $0.605$ after 20, and the largest ratio reaches $2.58$, because samples that are clipped still move when other samples' gradients change the shared parameters. Without the clip the fraction reaches $0.938$, the largest ratio $4.98$, and the KL estimate grows to $1.5065$ against $0.0660$ with the clip: clipping slows the drift a great deal, but it is not a constraint.

```python
# PPO's clip does not bound the ratio: several epochs with shared parameters push clipped samples outside the range.
import numpy as np
def t29_ppo_ratio_checks():
    r = np.random.default_rng(2904); X, A, k, N, eps = 200, 5, 8, 512, 0.2
    feats = r.normal(size=(X, A, k)); w_true = r.normal(size=k)
    def probs(th, x): z = feats[x] @ th; z = z - z.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True)
    th_old = np.zeros(k); xs = r.integers(0, X, N); p_old = probs(th_old, xs)
    acts = np.array([r.choice(A, p=p) for p in p_old]); lp_old = np.log(p_old[np.arange(N), acts])
    rew = feats[xs, acts] @ w_true + r.normal(0, 1.0, N); adv = (rew - rew.mean()) / rew.std()
    out = {}
    for clip in (True, False):
        th = th_old.copy(); hist = []
        for epoch in range(1, 21):
            for idx in r.permutation(N).reshape(8, -1):               # 8 minibatches of 64
                p = probs(th, xs[idx]); ratio = np.exp(np.log(p[np.arange(len(idx)), acts[idx]]) - lp_old[idx])
                score = feats[xs[idx], acts[idx]] - np.einsum('na,nak->nk', p, feats[xs[idx]])
                if clip:                                               # gradient of min(r A, clip(r) A) is r A score where active
                    active = ~(((adv[idx] > 0) & (ratio > 1 + eps)) | ((adv[idx] < 0) & (ratio < 1 - eps)))
                else: active = np.ones(len(idx), bool)
                th = th + 0.05 * ((active * ratio * adv[idx])[:, None] * score).mean(0)
            p = probs(th, xs); ratio = np.exp(np.log(p[np.arange(N), acts]) - lp_old)
            kl = np.mean((ratio - 1) - np.log(ratio))                  # k3 estimate of KL(old || new)
            if epoch in (1, 4, 10, 20): hist.append((epoch, np.mean(np.abs(ratio - 1) > eps), ratio.max(), kl))
        out["clipped" if clip else "unclipped"] = hist
    return out
for name, hist in t29_ppo_ratio_checks().items():
    for epoch, frac, rmax, kl in hist:
        print("%-9s epoch %2d: fraction of samples with ratio outside [0.8, 1.2] %.3f, max ratio %.2f, KL estimate %.4f" % (name, epoch, frac, rmax, kl))
```

## Implementation laboratory

```python
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
torch.manual_seed(0); rng = np.random.default_rng(0)

# The score-function gradient with and without a baseline: same mean, different variance.
logits = torch.tensor([0.5, 0.0, -0.5], requires_grad=True)
rewards = torch.tensor([10.0, 11.0, 12.0])                      # all positive, small differences
probs = logits.softmax(0).detach()
true_grad = torch.autograd.grad((logits.softmax(0) * rewards).sum(), logits)[0]
def estimate(baseline, n=20000):
    a = torch.multinomial(probs, n, replacement=True)
    score = F.one_hot(a, 3).float() - probs                     # d log pi(a) / d logits
    return (score * (rewards[a] - baseline)[:, None])
for b in [0.0, (probs * rewards).sum().item()]:
    g = estimate(b)
    print(f"baseline {b:5.2f}: mean {g.mean(0).numpy().round(3)}  var {g.var(0).sum().item():.3f}  (true {true_grad.numpy().round(3)})")

# Tanh-squashed Gaussian log-density with the change-of-variables correction.
mu, log_std = torch.zeros(2), torch.log(torch.tensor([0.5, 1.0]))
u = mu + log_std.exp() * torch.randn(100000, 2); a = torch.tanh(u)
logp = torch.distributions.Normal(mu, log_std.exp()).log_prob(u).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
# Check: the density integrates to ~1 over the box, estimated by importance sampling with a uniform proposal.
grid = torch.rand(400000, 2) * 2 - 1
ug = torch.atanh(grid.clamp(-0.999999, 0.999999))
dens = (torch.distributions.Normal(mu, log_std.exp()).log_prob(ug).sum(-1) - torch.log(1 - grid.pow(2)).sum(-1)).exp()
print("squashed-Gaussian density integrates to", (dens.mean() * 4).item())

# PPO clipped objective: gradient behaviour for both advantage signs.
def clip_obj(ratio, adv, eps=0.2):
    return torch.min(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)
for adv in [1.0, -1.0]:
    for r in [0.7, 1.0, 1.3]:
        ratio = torch.tensor(r, requires_grad=True)
        g, = torch.autograd.grad(clip_obj(ratio, torch.tensor(adv)), ratio)
        print(f"A={adv:+.0f} ratio={r}: objective {clip_obj(torch.tensor(r), torch.tensor(adv)).item():+.2f}, d/dratio {g.item():+.1f}")

def rollout_advantages(reward, value, next_value, terminated, truncated, gamma, lam):
    advantage = torch.empty_like(value)
    later = torch.zeros_like(value[0])
    for t in reversed(range(len(reward))):
        bootstrap = torch.where(terminated[t], 0, next_value[t])
        carry = torch.where(terminated[t] | truncated[t], 0, later)
        later = reward[t] + gamma * bootstrap - value[t] + gamma * lam * carry
        advantage[t] = later
    return advantage


observed = rollout_advantages(
    torch.tensor([[1., 2.], [10., 4.]]),
    torch.tensor([[2., 1.], [0., 2.]]),
    torch.tensor([[4., 2.], [100., 100.]]),
    torch.tensor([[False, False], [True, True]]),
    torch.tensor([[True, False], [False, False]]),
    gamma=0.9, lam=0.8,
)
torch.testing.assert_close(observed, torch.tensor([[2.6, 4.24], [10., 2.]]))

# A complete PPO agent on CartPole-like dynamics implemented inline (no external dependencies).
class CartPole:
    def __init__(self, n): self.n = n; self.reset()
    def reset(self, idx=None):
        if idx is None: self.s = rng.uniform(-0.05, 0.05, (self.n, 4)); self.t = np.zeros(self.n, int)
        else: self.s[idx] = rng.uniform(-0.05, 0.05, (len(idx), 4)); self.t[idx] = 0
        return self.s.copy()
    def step(self, a):
        x, xd, th, thd = self.s.T; f = np.where(a == 1, 10.0, -10.0)
        ct, st = np.cos(th), np.sin(th); temp = (f + 0.05 * thd ** 2 * st) / 1.1
        tha = (9.8 * st - ct * temp) / (0.5 * (4 / 3 - 0.1 * ct ** 2 / 1.1)); xa = temp - 0.05 * tha * ct / 1.1
        self.s = np.stack([x + 0.02 * xd, xd + 0.02 * xa, th + 0.02 * thd, thd + 0.02 * tha], 1); self.t += 1
        term = (np.abs(self.s[:, 0]) > 2.4) | (np.abs(self.s[:, 2]) > 0.21); trunc = self.t >= 500
        done = term | trunc; obs_next = self.s.copy()
        if done.any(): self.reset(np.where(done)[0])
        return self.s.copy(), np.ones(self.n), term, trunc, obs_next

class AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
        self.v = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
ac = AC(); opt = torch.optim.Adam(ac.parameters(), 3e-4); env = CartPole(8); obs = env.reset()
N, T, gamma, lam, eps_clip = 8, 128, 0.99, 0.95, 0.2
ep_lens, cur = [], np.zeros(N)
for it in range(60):
    S, A, LP, R, V, TERM, TRUNC, NEXTV = [], [], [], [], [], [], [], []
    with torch.no_grad():                                     # rollout under no_grad
        for t in range(T):
            o = torch.tensor(obs, dtype=torch.float32); dist = torch.distributions.Categorical(logits=ac.pi(o))
            a = dist.sample(); v = ac.v(o).squeeze(-1)
            obs2, r, term, trunc, final_obs = env.step(a.numpy())
            nv = ac.v(torch.tensor(final_obs, dtype=torch.float32)).squeeze(-1)   # bootstrap value of the true next state
            S.append(o); A.append(a); LP.append(dist.log_prob(a)); R.append(torch.tensor(r)); V.append(v)
            TERM.append(torch.tensor(term, dtype=torch.float32)); TRUNC.append(torch.tensor(trunc, dtype=torch.float32)); NEXTV.append(nv)
            cur += 1
            for i in np.where(term | trunc)[0]: ep_lens.append(cur[i]); cur[i] = 0
            obs = obs2
    adv = rollout_advantages(torch.stack(R).float(), torch.stack(V), torch.stack(NEXTV),
                             torch.stack(TERM).bool(), torch.stack(TRUNC).bool(), gamma, lam)
    ret = adv + torch.stack(V)
    S, A, LP, adv, ret = torch.cat(S), torch.cat(A), torch.cat(LP), adv.flatten(), ret.flatten()
    for epoch in range(4):
        for idx in torch.randperm(N * T).split(256):
            dist = torch.distributions.Categorical(logits=ac.pi(S[idx]))
            ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
            a_n = (adv[idx] - adv[idx].mean()) / (adv[idx].std() + 1e-8)
            pg = -torch.min(ratio * a_n, ratio.clamp(1 - eps_clip, 1 + eps_clip) * a_n).mean()
            vl = (ac.v(S[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
            loss = pg + 0.5 * vl - 0.01 * dist.entropy().mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
    with torch.no_grad():
        logr = torch.distributions.Categorical(logits=ac.pi(S)).log_prob(A) - LP
        approx_kl = ((logr.exp() - 1) - logr).mean().item(); clipfrac = ((logr.exp() - 1).abs() > eps_clip).float().mean().item()
    if it % 15 == 14:
        print(f"iter {it + 1}: mean episode length (last 20) {np.mean(ep_lens[-20:]):.0f}, approx KL {approx_kl:.4f}, clip fraction {clipfrac:.3f}")
```

### Check that PPO uses one ratio per action

A two-coordinate action has log-probabilities $(-0.2,-0.3)$ under the policy that collected it and $(-0.1,-0.25)$ under the new policy. If the coordinates are independent conditioned on the state, the joint log-probabilities are $-0.5$ and $-0.35$. The ratio is $e^{0.15}$, a single number for the whole action. Clipping two coordinate ratios separately changes the objective. If both policies use the same invertible transform to bound the action, its log-Jacobian appears in both log densities and cancels in the ratio. Elementwise clipping is not invertible and can put probability mass at the boundaries.

```python
import torch

old = torch.distributions.Independent(
    torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
)
action = old.sample((4,))
old_logp = old.log_prob(action).detach()
location = torch.tensor([0.25, -0.5], requires_grad=True)
new_base = torch.distributions.Normal(location, torch.ones(2))
joint = torch.distributions.Independent(new_base, 1).log_prob(action)
torch.testing.assert_close(joint, new_base.log_prob(action).sum(-1))
assert joint.shape == old_logp.shape == (4,)
assert joint.requires_grad and not action.requires_grad and not old_logp.requires_grad

critic_value = torch.ones(4, requires_grad=True)
advantage = (torch.arange(4.) - critic_value).detach()
ratio = (joint - old_logp).exp()
objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
(-objective.mean()).backward()
assert location.grad is not None and critic_value.grad is None
```

## Interview questions with model answers

**"Derive the policy gradient."** $\nabla J=\int R\nabla p_\theta=\mathbb{E}[R\nabla\log p_\theta(\tau)]$, and the log-trajectory gradient is $\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$ because dynamics do not depend on $\theta$; causality replaces $R$ by the reward-to-go, and a baseline by the advantage.

**"Why does a baseline not bias the gradient?"** The score has zero mean under the policy, so $\mathbb{E}[\nabla\log\pi(a\mid s)b(s)]=b(s)\nabla\sum_a\pi(a\mid s)=0$ for any action-independent $b$.

**"What problem do TRPO and PPO solve?"** A gradient step can change the policy so much that the next data come from a bad policy; they limit the change in action distributions, TRPO with a KL constraint solved by natural gradient and line search, PPO with a clipped surrogate that removes the incentive to move the probability ratio outside $[1-\epsilon,1+\epsilon]$.

**"Does PPO guarantee the ratio stays in the clip range?"** No: clipping removes the gradient from clipped samples, but other updates can still move them, and nothing enforces a KL bound; monitor KL and clip fraction and stop early if needed.

**"Why must old log-probabilities be frozen and advantages fixed during PPO epochs?"** They define the surrogate around the data-collecting policy; recomputing them makes ratios 1 and the advantages inconsistent with the data.

**"How do you handle bounded continuous actions?"** Squash a Gaussian with tanh and include the log-determinant correction in the log-probability, or use a Beta distribution; do not clip samples while computing the Gaussian log-probability of the unclipped value.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Policy-gradient methods are now central to language-model post-training (Chapters 35 and 36), so they are asked about in RL, LLM, and research-engineering interviews alike; the hard questions are about variance, trust regions, and implementation details that decide whether PPO works.

**Q1 (math). "Why can you replace the full return by the reward-to-go in REINFORCE, and what does it buy?"** The basic estimator is $\nabla J=\mathbb{E}[\sum_t\nabla\log\pi(a_t\mid s_t)\thinspace G_0]$, where $G_0$ is the total return. For a reward $r_{t'}$ received before time $t$, $\mathbb{E}[\nabla\log\pi(a_t\mid s_t)\thinspace r_{t'}]=0$, because conditional on the history up to $s_t$, $r_{t'}$ is fixed and $`\mathbb{E}_{a_t\sim\pi}[\nabla\log\pi(a_t\mid s_t)]=\sum_a\nabla\pi(a\mid s_t)=\nabla1=0`$. Past rewards therefore contribute only noise, and dropping them gives the reward-to-go estimator $\sum_t\nabla\log\pi(a_t\mid s_t)\thinspace G_t$ with $G_t=\sum_{t'\ge t}r_{t'}$, which is unbiased with lower variance. The same identity proves that subtracting any baseline $b(s_t)$ that does not depend on $a_t$ leaves the gradient unbiased. In the laboratory, on a ten-step problem with a Bernoulli policy, all three estimators have the same mean, while the variance is $93$ with the full return, $35$ with reward-to-go, and $6.1$ with reward-to-go minus the expected reward-to-go as baseline.

**Q2 (math). "What is the variance-minimizing constant baseline?"** For a single-step estimator $g=\nabla\log\pi(a)(R-b)$ with a scalar parameter, $\mathrm{Var}(g)=\mathbb{E}[(\nabla\log\pi)^2(R-b)^2]-(\mathbb{E}[g])^2$, and the second term does not depend on $b$ because the estimator is unbiased for every $b$. Minimizing the first term over $b$ gives $b^\ast=\mathbb{E}[(\nabla\log\pi)^2R]/\mathbb{E}[(\nabla\log\pi)^2]$: the expected return weighted by the squared score. In the laboratory's one-step example with a Gaussian policy and reward $2+a^2$, the variance is $30.8$ without a baseline, $9.9$ with the mean reward $3.0$, and $5.9$ with the optimal $b^\ast=5.0$. It differs from the plain mean return $\mathbb{E}[R]$, which is the usual practical choice, when rewards correlate with the magnitude of the score. For vector parameters, the optimal baseline is per coordinate. In practice a learned state-value function $V(s)$ is used as the baseline, giving the advantage $A=G-V(s)$, which is close to optimal and adapts to the state; group-relative methods for language models (GRPO, Chapter 36) use the mean reward of several samples for the same prompt, a Monte Carlo estimate of $V$.

**Q3 (math). "Derive the natural policy gradient and explain TRPO's constraint."** The ordinary gradient is the steepest ascent direction in the Euclidean metric on parameters, which depends on the parametrization. Measuring step size instead by the KL divergence between the old and new policies, which to second order is $\tfrac12\delta^\top F\delta$ with the Fisher information $F=\mathbb{E}[\nabla\log\pi\nabla\log\pi^\top]$, the steepest-ascent problem $\max_\delta g^\top\delta$ subject to $\tfrac12\delta^\top F\delta\le\epsilon$ has the Lagrangian solution $\delta\propto F^{-1}g$, with step size $\sqrt{2\epsilon/(g^\top F^{-1}g)}$. This direction is invariant to reparametrizing the policy. TRPO solves $F^{-1}g$ by conjugate gradients using Fisher–vector products, without forming $F$, then performs a backtracking line search to ensure the actual KL constraint holds and the surrogate objective improves. The justification is a monotonic improvement bound (Kakade and Langford; Schulman et al., 2015): the true improvement is at least the surrogate improvement minus a penalty proportional to the maximum KL divergence, under the bound's worst-state divergence and approximation conditions. Practical sample-average KL constraints and approximate optimization do not by themselves guarantee progress.

**Q4 (math). "Write PPO's clipped objective and say exactly when its gradient is zero."** With ratio $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\text{old}}(a_t\mid s_t)$ and advantage $A_t$, PPO maximizes $\mathbb{E}[\min(r_tA_t,\thinspace\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)A_t)]$. For $A_t>0$, the objective is $r_tA_t$ for $r_t<1+\epsilon$ and the constant $(1+\epsilon)A_t$ beyond, so once the probability of a good action has risen by more than $\epsilon$, that sample contributes no gradient. For $A_t<0$, it is $r_tA_t$ for $r_t>1-\epsilon$ and constant below, so once a bad action's probability has fallen enough, the push stops. The minimum makes the objective a pessimistic bound: when $r_t$ moves in the direction that makes the objective worse (a good action becoming less likely), the unclipped term is smaller and is used, so the gradient still corrects it. Clipping does not bound the ratio itself; with several epochs and large learning rates, ratios outside the range occur (the short questions above discuss this), which is why implementations also monitor the approximate KL and stop epochs early when it exceeds a threshold.

**Q5 (depth). "List the PPO implementation details that matter most."** Studies that reproduced PPO (Engstrom et al., 2020; Huang et al., 2022, "The 37 implementation details of PPO") found that code-level choices matter as much as the clipping objective. The most important ones are: generalized advantage estimation with $\lambda\approx0.95$; normalizing advantages within each minibatch; normalizing observations and scaling rewards by a running estimate of the return's standard deviation; orthogonal initialization with a small scale for the policy output layer, so the initial policy is near uniform; Adam with a linearly annealed learning rate and global gradient clipping at about $0.5$; several epochs over the rollout data with shuffled minibatches; value-function clipping (whose benefit is disputed); an entropy bonus for exploration in discrete action spaces; and correct handling of truncated episodes when bootstrapping (Chapter 27's main text). Engstrom et al. found that much of PPO's advantage over TRPO in their experiments came from these optimizations rather than from the clipped objective. For language-model RLHF, additional details concern KL penalties to a reference model, per-token versus sequence-level rewards, and padding.

**Q6 (math). "For a Gaussian policy, give the score function, and explain why the variance of policy-gradient estimates blows up as the policy becomes deterministic."** For $\pi(a\mid s)=\mathcal{N}(\mu_\theta(s),\sigma^2)$, $\nabla_\mu\log\pi(a\mid s)=(a-\mu)/\sigma^2$ and $\nabla_{\log\sigma}\log\pi=((a-\mu)^2/\sigma^2)-1$. Since $a-\mu$ has standard deviation $\sigma$, the score for the mean has magnitude of order $1/\sigma$, and the policy-gradient estimate $\mathbb{E}[(a-\mu)/\sigma^2\thinspace A]$ has variance growing like $1/\sigma^2$ as $\sigma\to0$, while its expectation stays finite (it approaches $\partial A/\partial a$ by Stein's lemma when $A$ is smooth in $a$). This is one reason deterministic policy gradients (DDPG, TD3) differentiate the critic with respect to the action instead, and why stochastic policy-gradient methods need a floor on the policy's standard deviation or an entropy bonus. The reparameterization alternative, $a=\mu+\sigma\epsilon$, gives the estimator $\partial Q/\partial a\cdot\partial a/\partial\theta$, whose variance does not blow up, but requires a differentiable critic, which SAC uses (Chapter 30).

**Q7 (depth). "Why is PPO called on-policy if it reuses data for several epochs, and what limits the reuse?"** PPO collects a batch with the current policy, then performs several gradient epochs on it, so after the first minibatch the data are slightly off-policy. The importance ratio in the surrogate corrects for this to first order, and clipping limits how far the policy moves from the data-collecting policy, so the correction remains accurate. The reuse is limited to a few epochs (often 3 to 10) because the surrogate is a good approximation only near the old policy, beyond which the importance weights and advantages, which were estimated under the old policy and its value function, become stale. Off-policy methods such as SAC can reuse data many times through a replay buffer and Q-learning-style targets, which makes them far more sample-efficient in continuous control, while PPO is preferred when simulation is cheap and parallel, when stability matters more than samples, or when the action space is discrete and huge, as in language models.

**Q8 (debugging). "In your PPO run the policy entropy drops to near zero within a few iterations and returns stop improving. What happened, and what do you change?"** The policy has become nearly deterministic before discovering better behaviour, so exploration stopped. Typical causes are a learning rate or number of epochs that is too large, so each update moves the policy far (check the approximate KL per update and the clip fraction, which should be modest, around 0.1 to 0.3); unnormalized advantages with large magnitude; reward scales that make a few trajectories dominate; a policy output layer initialized with large weights; or a missing entropy bonus. Changes, in order of preference: reduce the learning rate or epochs, or add KL-based early stopping; normalize advantages and scale rewards; add or increase the entropy coefficient (for example $0.01$ for discrete actions); initialize the output layer with small weights. In language-model RL, entropy collapse appears as repetitive, low-diversity outputs, and remedies include clipping only the upper ratio more loosely ("clip-higher"), a KL penalty to the reference model, and sampling at a higher temperature (Chapter 36).

**Q9 (depth). "Actor-critic methods introduce bias through the critic. When does this hurt, and how is it controlled?"** Replacing the Monte Carlo return by a bootstrapped estimate $r+\gamma V(s')$ reduces variance but introduces bias proportional to the critic's error, and a biased gradient can converge to a suboptimal policy or fail to improve. The bias hurts most when the critic is poor: early in training, under distribution shift as the policy changes, and in sparse-reward problems in which the value function is nearly constant except near rewards. GAE's $\lambda$ trades bias against variance continuously, with $\lambda=1$ unbiased given a correct baseline. Other controls are training the critic with more steps or a larger learning rate than the actor, using a separate network or a separate head with its own loss weight, normalizing value targets (for example PopArt), and compatible function approximation, in which the critic's features are the policy's score, which makes the approximate gradient exact (Sutton et al., 2000), a theoretical rather than practical tool.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: on a 10-step problem with a per-step Bernoulli policy and rewards depending on actions,
# compare variances of full-return, reward-to-go, and reward-to-go with baseline estimators (theta scalar).
theta = 0.3; p = 1 / (1 + np.exp(-theta)); T = 10; n = 200_000
a = (rng.random((n, T)) < p).astype(float); r = a + 0.5 * rng.standard_normal((n, T))
score = a - p                                           # d/dtheta log pi for a Bernoulli-logit policy
G0 = r.sum(1, keepdims=True); Gt = np.cumsum(r[:, ::-1], 1)[:, ::-1]
b = np.array([(T - t) * p for t in range(T)])           # expected reward-to-go, a valid baseline
full = (score * G0).sum(1); rtg = (score * Gt).sum(1); rtgb = (score * (Gt - b)).sum(1)
print("Q1 means (all unbiased):", np.round([full.mean(), rtg.mean(), rtgb.mean()], 3), " exact:", round(T * p * (1 - p), 3))
print("Q1 variances, full / reward-to-go / with baseline:", np.round([full.var(), rtg.var(), rtgb.var()], 3))

# Q2: optimal constant baseline vs mean baseline in a one-step problem.
mu = 0.0; sig = 1.0; acts = rng.normal(mu, sig, 1_000_000); sc = (acts - mu) / sig ** 2; R = 2.0 + acts ** 2
bstar = np.mean(sc ** 2 * R) / np.mean(sc ** 2)
for name, bb in (("none", 0.0), ("mean", R.mean()), ("optimal", bstar)):
    print(f"Q2 baseline {name:7s} b = {bb:6.3f}: variance {np.var(sc * (R - bb)):.3f}")

# Q4: gradient of the clipped objective is zero for A > 0 once r > 1 + eps, and nonzero when r < 1 - eps.
eps = 0.2
for rv, A in ((1.3, 1.0), (1.1, 1.0), (0.7, 1.0), (0.7, -1.0)):
    rt = torch.tensor(rv, requires_grad=True); obj = torch.min(rt * A, torch.clamp(rt, 1 - eps, 1 + eps) * A); obj.backward()
    print(f"Q4 r={rv}, A={A:+.0f}: d objective / d r = {rt.grad.item():+.1f}")

# Q3: natural gradient for a Gaussian mean with known sigma is sigma^2 times the vanilla gradient.
sig3 = 0.5; acts3 = rng.normal(0.0, sig3, 1_000_000); s3 = acts3 / sig3 ** 2; Rw = -(acts3 - 1.0) ** 2
g = np.mean(s3 * Rw); F = np.mean(s3 ** 2)
print("Q3 Fisher:", round(F, 3), " 1/sigma^2:", 1 / sig3 ** 2, " natural gradient:", round(g / F, 4), " sigma^2 * gradient:", round(sig3 ** 2 * g, 4))

# Q6: variance of the score-function gradient for the mean grows like 1/sigma^2 as sigma -> 0.
for sg in (1.0, 0.1, 0.01):
    a6 = rng.normal(0.0, sg, 400_000); est = (a6 / sg ** 2) * (-(a6 - 1.0) ** 2)
    print(f"Q6 sigma={sg}: mean {est.mean():.3f} (true 2.0), variance {est.var():.3e}")
```

**Q10 (math). "State and prove the policy-gradient theorem in its state-occupancy form."** Differentiate $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ with $Q^\pi=R+\gamma PV^\pi$: $\nabla V^\pi(s)=\sum_a\nabla\pi(a\mid s)Q^\pi(s,a)+\gamma\sum_{s'}P_\pi(s,s')\nabla V^\pi(s')$. This is a Bellman equation with reward $g(s)=\sum_a\nabla\pi Q^\pi$, so $\nabla V^\pi=\sum_t\gamma^tP_\pi^tg$ and $\nabla J=\frac1{1-\gamma}\mathbb E_{d^\pi_\mu}\mathbb E_\pi[\nabla\log\pi\thinspace Q^\pi]$. Points to add: the dynamics are never differentiated; states must be weighted by the discounted occupancy, and the common undiscounted average is not the gradient of $J$; for tabular softmax the gradient is $d(s)\pi(a\mid s)A(s,a)/(1-\gamma)$, whose factor $\pi(a\mid s)$ starves improbable good actions.

**Q11 (math). "What is compatible function approximation, and how does it connect to the natural gradient?"** If the critic is linear in the score features, $f_w=w^\top\nabla\log\pi$, and fitted by least squares under $d^\pi\times\pi$, the normal equations $\mathbb E[(Q-f_w)\nabla\log\pi]=0$ make the gradient with $f_w$ equal to the true gradient, however poor $f_w$ is elsewhere. The fitted weights are $w^\ast=F^{-1}\mathbb E[\nabla\log\pi Q]$, the natural gradient up to the factor $1-\gamma$. So NPG is "regress the advantage on the score features, then step along the weights"; for tabular softmax this is $\pi\leftarrow\pi\exp(\eta A/(1-\gamma))$, mirror descent with the KL divergence. Its practical consequence is speed: in the laboratory NPG reaches the optimum in 65 iterations where gradient ascent needs 3,355, and in 150 where gradient ascent is stuck on a plateau from a bad start.

**Q12 (math). "Can policy gradient get stuck in a bad local optimum?"** For direct or tabular softmax parameterizations with exact gradients and a start distribution of full support, no: the gradient-domination inequality, derived from the performance-difference lemma, bounds the suboptimality by the distribution-mismatch coefficient times a first-order stationarity measure, so stationary points are global optima. But the objective is non-concave and can be very flat: softmax PG converges at $O(1/t)$ with constants depending on the initial probability of optimal actions, and can need a number of iterations exponential in $\vert S\vert$ and doubly exponential in the effective horizon (Li et al., 2021). Entropy regularization and natural gradients remove the dependence. With function approximation, restricted policy classes and sampled gradients add approximation and estimation error, governed by coverage. Local optima in practice come from parameterizations that cannot represent the optimal policy and from exploration failures, not from the tabular landscape.

**Q13 (math). "Derive the bound that justifies trust regions, and say why TRPO does not use it directly."** With $\bar A(s)=\mathbb E_{\pi'}A^\pi(s,\cdot)$, the performance-difference lemma gives $J(\pi')-J(\pi)=\frac1{1-\gamma}\mathbb E_{d^{\pi'}}[\bar A]$. Replacing $d^{\pi'}$ by $d^\pi$ costs at most $\Vert d^{\pi'}-d^\pi\Vert_1\max\vert\bar A\vert$, and the resolvent identity bounds the occupancy shift by $\frac{2\gamma}{1-\gamma}\mathbb E_{d^\pi}[\mathrm{TV}]$. Hence $J(\pi')-J(\pi)\ge\frac1{1-\gamma}\mathbb E_{d^\pi}[\bar A]-\frac{2\gamma\varepsilon}{(1-\gamma)^2}\mathbb E_{d^\pi}[\mathrm{TV}]$ (Achiam et al., 2017). Maximizing the right side guarantees monotone improvement, but the penalty grows like $(1-\gamma)^{-2}$ and certifies only tiny steps; in the laboratory it is negative for every large step although only 54 percent of those steps actually lose value. TRPO therefore keeps the surrogate and imposes a fixed average-KL radius, chosen empirically, which Pinsker's inequality links to the average TV in the bound.

## Exercises

**Exercise 29.1.** For a softmax policy over three actions with probabilities $(0.5,0.3,0.2)$, the sampled action is 2 with advantage $+2$. What is the policy-gradient update direction on the logits?

*Solution.* $\hat A(e_a-\pi)=2\thinspace ((0,1,0)-(0.5,0.3,0.2))=(-1,1.4,-0.4)$.

**Exercise 29.2.** Show that the optimal constant baseline minimizing the variance of a single-sample REINFORCE estimator is $b^\ast=\mathbb{E}[\Vert g\Vert^2R]/\mathbb{E}[\Vert g\Vert^2]$, where $g=\nabla\log\pi$.

*Solution.* $\mathrm{Var}(g(R-b))$ summed over components equals $\mathbb{E}[\Vert g\Vert^2(R-b)^2]-\Vert\mathbb{E}[gR]\Vert^2$; differentiating in $b$ gives $-2\mathbb{E}[\Vert g\Vert^2(R-b)]=0$.

**Exercise 29.3.** With $\epsilon=0.2$ and a negative advantage, the ratio of a sample has reached 1.5 during an update epoch. What is the gradient of the clipped objective with respect to the ratio?

*Solution.* For $A<0$ and $r>1+\epsilon$, the min selects the unclipped term $rA$ (smaller), so the gradient is $A$, pushing the ratio down. Clipping only removes gradients that would improve the objective beyond the clip range.

**Exercise 29.4.** Show that $`\mathbb{E}_{a\sim\pi_{\text{old}}}[(r-1)-\log r]=D_{\mathrm{KL}}(\pi_{\text{old}}\Vert\pi_\theta)`$ with $r=\pi_\theta/\pi_{\text{old}}$, and that each term is nonnegative.

*Solution.* $\mathbb{E}[r]=\sum_a\pi_\theta(a)=1$, so $\mathbb{E}[r-1]=0$ and $\mathbb{E}[-\log r]=D_{\mathrm{KL}}(\pi_{\text{old}}\Vert\pi_\theta)$. Each term $x-1-\log x\ge0$ for $x>0$.

**Exercise 29.5.** Why might an RLHF PPO run show reward rising while the KL to the reference grows rapidly, and what would you do?

*Solution.* The policy is exploiting the reward model, moving away from the reference distribution into regions where the reward model is unreliable (reward hacking). Increase the KL penalty coefficient or use an adaptive KL target, lower the learning rate, check samples, and evaluate with held-out reward models or human judgments (Chapter 36).

**Exercise 29.6.** For a tabular softmax policy, show that $\partial J/\partial\theta_{s,a}=d^\pi_\mu(s)\pi(a\mid s)A^\pi(s,a)/(1-\gamma)$.

*Solution.* $\partial\log\pi(b\mid s)/\partial\theta_{s,a}=\mathbf 1[a=b]-\pi(a\mid s)$, so $\sum_b\pi(b\mid s)(\mathbf 1[a=b]-\pi(a\mid s))Q(s,b)=\pi(a\mid s)(Q(s,a)-V(s))$; the occupancy-form theorem supplies the factor $d(s)/(1-\gamma)$.

**Exercise 29.7.** Show that the NPG update for a tabular softmax policy, $\theta\leftarrow\theta+\eta A^\pi/(1-\gamma)$, is the solution of $\max_{\pi'}\sum_a\pi'(a\mid s)A^\pi(s,a)-\frac{1-\gamma}\eta D_{\mathrm{KL}}(\pi'(\cdot\mid s)\Vert\pi(\cdot\mid s))$ in each state.

*Solution.* The maximizer of a linear term plus a KL penalty to $\pi$ is $\pi'\propto\pi\exp(\eta A/(1-\gamma))$ (the Gibbs variational principle of Chapter 30's soft policy improvement), which is the softmax of $\theta+\eta A/(1-\gamma)$.

**Exercise 29.8.** Prove $\Vert x^\top(I-\gamma P)^{-1}\Vert_1\le\Vert x\Vert_1/(1-\gamma)$ for a stochastic matrix $P$.

*Solution.* $(I-\gamma P)^{-1}=\sum_t\gamma^tP^t$ has nonnegative entries and row sums $1/(1-\gamma)$, so $`\Vert x^\top(I-\gamma P)^{-1}\Vert_1\le\sum_i\vert x_i\vert\sum_j[(I-\gamma P)^{-1}]_{ij}=\Vert x\Vert_1/(1-\gamma)`$.

**Exercise 29.9.** In the PPO laboratory, why can the ratio of a clipped sample keep growing although its own gradient is zero?

*Solution.* The parameters are shared: every other sample's gradient changes $\theta$, and with it the probability of the clipped sample's action. Clipping removes only that sample's own incentive. Nothing in the objective penalizes the change, unless a KL term or a rollback (Truly PPO) adds one.

## Fundamentals and follow-up

### Score-function gradients

**Fundamentals.** A policy chooses a binary action with probabilities $p$ and $1-p$. Only the first action gets reward 1. What is the expected reward?

**Follow-up.** Let $p=\sigma(\theta)=1/(1+e^{-\theta})$. Derive the expected score-function gradient for this reward and explain why a fixed baseline leaves it unchanged.

### Worked solutions

**Fundamentals.** It is $p\cdot1+(1-p)\cdot0=p$.

**Follow-up.** The score for the rewarded action is $d\log p/d\theta=p'/p=1-p$, so the expected reward times score is $p(1-p)$. The other action contributes zero reward. The expected score itself is zero because summing each probability times its logarithmic derivative gives the derivative of $p+(1-p)=1$. Subtracting a constant baseline thus changes no expected gradient.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Sutton and Barto, chapter 13, derives the policy-gradient theorem and actor-critic methods; Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) covers policy optimization including TRPO and PPO. OpenAI's Spinning Up documentation is a clear practical introduction. Primary sources: Williams, "Simple statistical gradient-following algorithms" (1992); Sutton et al., "Policy gradient methods for reinforcement learning with function approximation" (2000); Kakade, "A natural policy gradient" (2002); Kakade and Langford (2002); Schulman et al., "TRPO" (2015), "GAE" (2016), and "Proximal policy optimization algorithms" (2017); Mnih et al., "A3C" (2016); Espeholt et al., "IMPALA" (2018); Engstrom et al., "Implementation matters in deep policy gradients" (2020); Huang et al., "The 37 implementation details of PPO" (ICLR blog track, 2022); Ouyang et al., "InstructGPT" (2022) for PPO on language models. Theory sections: Konda and Tsitsiklis, "Actor-critic algorithms" (2000); Borkar (1997) on two-timescale stochastic approximation; Thomas (2014) and Nota and Thomas (2020) on the discounted state distribution; Agarwal, Kakade, Lee and Mahajan, "On the theory of policy gradient methods" (JMLR 2021); Mei, Xiao, Szepesvári and Schuurmans (2020); Li, Wei, Chi and Chen, "Softmax policy gradient methods can take exponential time to converge" (2021); Cen et al. (2021); Lan, "Policy mirror descent" (2022); Xiao, "On the convergence rates of policy gradient methods" (2022); Achiam, Held, Tamar and Abbeel, "Constrained policy optimization" (2017); Tucker et al., "The mirage of action-dependent baselines" (2018); Gu et al. (2017) for Q-Prop; Wang et al., "Truly proximal policy optimization" (2019); Ilyas et al., "A closer look at deep policy gradients" (2020); Huang et al., "PPO-Clip attains global optimality" (2023); Xie et al., "Simple policy optimization" (2024). Agarwal, Jiang, Kakade and Sun, *Reinforcement Learning: Theory and Algorithms*, chapters on policy gradients and NPG, collects the convergence results.
