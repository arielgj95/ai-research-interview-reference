# Continuous control, offline RL, imitation, and model-based RL

A motor command can take any value in a range. When there are several motors, you cannot try every combination to find the one with the highest estimated return. One solution is to train an actor that proposes a command and a critic that estimates how good it is. This works with data collected as the robot explores. If all you have is a fixed data set, the critic has to make decisions about commands the robot may never have tried. That changes which learning strategies you can trust.

## Off-policy actor-critic for continuous actions

### The deterministic policy gradient

Let $\mu_\theta(s)$ be the action prescribed by a deterministic actor with parameters $\theta$. Let $Q^{\mu_\theta}(s,a)$ be the expected discounted return if we first execute action $a$ and then follow that actor. To derive the update, consider a finite set of states, continuous actions, and a discount $0\le\gamma<1$. Assume the actor, mean rewards, and transition probabilities are differentiable near the actor's current actions.

The actor's value is $V^\mu(s)=Q^\mu(s,\mu_\theta(s))$. If we change $\theta$, the prescribed first action changes. The value also changes because all the later actions are now chosen by a different actor. We can keep the two effects separate. The first-action term is the ordinary chain rule,

```math
g(s)=D_\theta\mu_\theta(s)^\top\nabla_a Q^\mu(s,a)\big|_{a=\mu_\theta(s)}.
```

Here $D_\theta\mu_\theta(s)$ has one row per action coordinate and one column per actor parameter. For the future-action term, hold the first action fixed and use $Q^\mu(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\mu(s')$, where $R$ is the mean reward and $P$ is the transition law. Only the continuation value depends on $\theta$ in this partial derivative. Writing $P_\mu(s,s')=P(s'\mid s,\mu_\theta(s))$, the two effects give

```math
\nabla_\theta V^\mu(s)=g(s)+\gamma\sum_{s'}P_\mu(s,s')\nabla_\theta V^\mu(s').
```

Iterating the recursion substitutes one more future step each time. The remaining term goes to zero because $\gamma^k\to0$ and the value gradients are bounded over the finite state set at the current parameters. For $J(\theta)=\mathbb E_{s_0\sim\rho_0}[V^\mu(s_0)]$, with initial distribution $\rho_0$ fixed, this gives

```math
\nabla_\theta J=\sum_{t\ge0}\gamma^t\mathbb E_\mu[g(s_t)].
```

Equivalently, if $d_\mu$ is the probability distribution that weights the time-$`t`$ state law by $(1-\gamma)\gamma^t$, then $\nabla_\theta J=\mathbb E_{s\sim d_\mu}[g(s)]/(1-\gamma)$. This is the discounted deterministic policy gradient (Silver et al., 2014). In an implementation, a learned critic $Q_\phi$ supplies the action derivative. The actor can use states drawn from a replay buffer because it evaluates its current action itself at each sampled state. The buffer's state distribution can differ from $d_\mu$, so the replay-weighted actor update is generally an approximation to the displayed gradient. Coverage near the actor's actions and accuracy of the critic's slopes both matter.

### DDPG

DDPG (Lillicrap et al., 2016) combines the deterministic actor with DQN's machinery. The critic regresses onto targets computed with target networks for both actor and critic. The replay transition contains reward $r$ and successor $s'$, and $d$ is one when it truly ends the return and zero otherwise.

```math
y=r+\gamma(1-d)\thinspace Q_{\phi^-}\big(s',\mu_{\theta^-}(s')\big),\qquad\mathcal{L}(\phi)=\mathbb{E}\big[(Q_\phi(s,a)-y)^2\big],
```

and the actor maximizes $`\mathbb{E}_s[Q_\phi(s,\mu_\theta(s))]`$, with the critic's parameters held fixed during the actor's step (the gradient flows through the critic into the action, but only the actor is updated). Exploration adds noise to the actor's output (Gaussian or Ornstein-Uhlenbeck), and targets are updated by Polyak averaging. Actions are bounded by a tanh on the actor's output, scaled to the action range; hard clipping would zero the gradient for actions at the bounds.

DDPG is brittle. The actor exploits errors in the critic: wherever the critic overestimates, the actor moves there, and since the critic is trained only on visited actions, its errors in unvisited regions are never corrected. Overestimation from the maximization (now done by gradient ascent) compounds through bootstrapping, as in Q-learning.

### TD3

TD3 (Fujimoto, van Hoof, and Meger, 2018) adds three fixes. **Clipped double Q-learning**: train two critics and use the minimum of the two target critics in the target,

```math
y=r+\gamma(1-d)\min_{i=1,2}Q_{\phi_i^-}(s',\tilde a'),
```

which counteracts overestimation with deliberate pessimism (it tends to underestimate, which is less harmful because the actor does not exploit underestimated regions). **Target policy smoothing**: compute $\tilde a'=\mathrm{clip}\big(\mu_{\theta^-}(s')+\mathrm{clip}(\epsilon,-c,c),\thinspace a_{\min},a_{\max}\big)$ with small Gaussian noise $\epsilon$, so the target averages the critic over a neighbourhood of the target action and sharp spurious peaks in the critic cannot be exploited; this noise is a regularizer, distinct from the exploration noise used when acting. **Delayed policy updates**: update the actor (and the target networks) once every two critic updates, letting the critic settle before the actor follows its gradient.

### Soft actor-critic

SAC (Haarnoja et al., 2018) optimizes a maximum-entropy objective,

```math
J(\pi)=\mathbb{E}\Big[\sum_t\gamma^t\big(r_{t+1}+\alpha\thinspace \mathcal{H}(\pi(\cdot\mid s_t))\big)\Big],
```

rewarding the policy for acting as randomly as possible while still achieving high return, with temperature $\alpha$ setting the trade-off. Entropy encourages exploration, prevents premature collapse to a deterministic policy, captures multiple good behaviours, and makes the optimization smoother.

**Soft Bellman equations.** The soft action value satisfies the equations below, where $r(s,a)$ is the conditional mean immediate reward and the successor expectation is under $P(\cdot\mid s,a)$.

```math
Q(s,a)=r(s,a)+\gamma\thinspace \mathbb{E}_{s'}\big[V(s')\big],\qquad V(s)=\mathbb{E}_{a\sim\pi}\big[Q(s,a)-\alpha\log\pi(a\mid s)\big].
```

**Soft policy improvement.** Fix the state $s$ and view $Q(s,a)$ as a function of the action. Take $\alpha>0$ and use a specified measure to define action densities. For continuous actions this is usually Lebesgue measure on the allowed set. If $Z=\int e^{Q(s,a)/\alpha}\thinspace da$ is finite and positive, the policy maximizing $`\mathbb{E}_{a\sim\pi}[Q(s,a)-\alpha\log\pi(a\mid s)]`$ is the Boltzmann distribution

```math
\pi^\ast(a\mid s)=\frac{\exp\big(Q(s,a)/\alpha\big)}{\int\exp\big(Q(s,a')/\alpha\big)da'},\qquad V(s)=\alpha\log\int\exp\big(Q(s,a)/\alpha\big)da.
```

*Derivation.* $`\mathbb{E}_\pi[Q-\alpha\log\pi]=-\alpha\thinspace \mathbb{E}_\pi[\log\pi-Q/\alpha]=-\alpha D_{\mathrm{KL}}(\pi\Vert\pi^\ast)+\alpha\log Z`$, with $Z$ the normalizer of $\exp(Q/\alpha)$; maximizing over $\pi$ makes the KL zero. $\square$ On a finite action set, the soft value lies between the largest $Q$ and that value plus $\alpha\log|\mathcal A|$, so it approaches the largest $Q$ as $\alpha$ tends to zero. A continuous action set needs its own integrability and regularity conditions. For example, on $[-1,1]$ with $Q=0$, the partition function is two and the optimum is the uniform density $1/2$. With the same flat $Q$ on the whole real line, $Z$ is infinite, so there is no Boltzmann density. Uniform policies on $[-A,A]$ give objective $\alpha\log(2A)$, which can increase without bound. The same closed form, with a reference policy in place of the uniform measure, gives the optimal KL-regularized policy used in RLHF and DPO (Chapter 36).

**The algorithm.** SAC learns two critics with clipped double-Q targets that include the entropy term,

```math
y=r+\gamma(1-d)\Big(\min_iQ_{\phi_i^-}(s',a')-\alpha\log\pi_\theta(a'\mid s')\Big),\qquad a'\sim\pi_\theta(\cdot\mid s'),
```

using the current policy to sample $a'$ (no target actor is needed, because the stochastic policy and the entropy term already smooth the target). The actor minimizes the KL divergence to the Boltzmann policy of the current critic, which reduces to

```math
\mathcal{L}(\theta)=\mathbb{E}_{s\sim\mathcal{D},\ \epsilon\sim\mathcal{N}}\Big[\alpha\log\pi_\theta(a_\theta(s,\epsilon)\mid s)-\min_iQ_{\phi_i}\big(s,a_\theta(s,\epsilon)\big)\Big],
```

with actions reparameterized as $a_\theta(s,\epsilon)=\tanh(\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon)$ so that gradients flow from $Q$ into the policy parameters through the sampled action (`rsample()` in PyTorch, not `sample()`, which would block the gradient). The tanh squashing requires the log-density correction $-\sum_j\log(1-\tanh^2u_j)$, plus a constant for scaling to the action range; it is needed even when actions are far from the bounds. A squashed Gaussian can put much probability close to the bounds for some parameters, but its density at the endpoint need not be large. For fixed finite variance in one dimension, the Gaussian density decays as $e^{-u^2/(2\sigma^2)+O(|u|)}$ as $|u|$ grows. The reciprocal tanh derivative grows only as a constant times $e^{2|u|}$, so their product tends to zero as the executed action approaches either endpoint. Log standard deviations are clamped (for example to $[-20,2]$) to avoid numerical extremes. The actor uses the current critics and states sampled from replay; the critics' targets use the target critics.

**Automatic temperature tuning.** Choosing $\alpha$ by hand is difficult because the right value depends on the reward scale. SAC instead adjusts $\alpha$ to keep the policy's entropy near a target $\bar{\mathcal{H}}$, commonly $-|\mathcal{A}|$ (the negative of the action dimension), by minimizing

```math
\mathcal{L}(\alpha)=\mathbb{E}_{a\sim\pi}\big[-\alpha\big(\log\pi(a\mid s)+\bar{\mathcal{H}}\big)\big],
```

optimizing $\log\alpha$ for positivity: when entropy falls below the target, $\alpha$ rises, and vice versa. A common bug is to backpropagate this loss into the policy or to use the wrong sign. The target entropy is negative because differential entropy of a continuous distribution can be negative: a Gaussian with standard deviation 0.1 has entropy about $-0.88$ nats per dimension.

**Practicalities.** Training starts with a period of uniformly random actions to fill the buffer. Observations and actions should be normalized; reward scale interacts with $\alpha$ (doubling rewards is equivalent to halving $\alpha$). Polyak conventions differ (some write $\tau$ for the weight on the online network, others for the weight on the target), a frequent source of bugs. Exploding critic losses usually indicate overestimation, too-high learning rates, or reward scale problems. TD3 sometimes outperforms SAC on deterministic tasks where entropy is unhelpful. Both are subject to the deadly triad, mitigated by clipped double Q, target networks, and more critics: ensembles of 5 to 10 critics with a minimum over a random subset (REDQ) allow much higher update-to-data ratios. Goal-conditioned critics $Q(s,a,g)$ with hindsight relabelling (replaying failed episodes as successes for the goals actually reached) make sparse-reward manipulation learnable.

### Check the density in the units of the action

Let $u$ be the Gaussian sample before squashing and let the executed action be $a=b+c\tanh u$ with center $b$ and positive half-range $c$. The derivative is $da/du=c(1-\tanh^2u)$. A short interval in $u$ and its image in $a$ contain the same probability. Dividing by the new interval's width gives

```math
\log p_A(a)=\log p_U(u)-\log c-\log(1-\tanh^2u).
```

For independent coordinates add the terms over the action dimensions. Take $b=3$, $c=2$ and $u=0$ under a standard normal. Then $a=3$, $da/du=2$, and the density there is half the standard normal density at zero. The fixed $\log c$ term contributes no actor gradient at fixed temperature. It does shift differential entropy, so a temperature controller needs a target expressed in the same action units. [Soft Actor-Critic documentation](https://spinningup.openai.com/en/latest/algorithms/sac.html)

```python
import math
import torch
from torch.nn import functional as F

u = torch.tensor([[0.0, 0.4]], dtype=torch.float64, requires_grad=True)
scale = torch.tensor([2., 0.5], dtype=u.dtype)
center = torch.tensor([3., 1.], dtype=u.dtype)
normal = torch.distributions.Normal(torch.zeros_like(u), torch.ones_like(u))
action = center + scale * u.tanh()
log_tanh_jacobian = 2 * (math.log(2) - u - F.softplus(-2 * u))
log_density = (normal.log_prob(u) - scale.log() - log_tanh_jacobian).sum(-1)
manual = (normal.log_prob(u) - (scale * (1 - u.tanh().square())).log()).sum(-1)
torch.testing.assert_close(log_density, manual)
temperature = torch.tensor(0.1, dtype=u.dtype, requires_grad=True)
actor_loss = (temperature.detach() * log_density - action.sum(-1)).mean()
actor_grad, actor_temp_grad = torch.autograd.grad(actor_loss, (u, temperature), allow_unused=True)
assert actor_grad.abs().sum() > 0 and actor_temp_grad is None
temp_loss = -(temperature * (log_density.detach() - 2)).mean()
temp_actor_grad, temp_grad = torch.autograd.grad(temp_loss, (u, temperature), allow_unused=True)
assert temp_actor_grad is None and torch.isfinite(temp_grad)
```

## Offline reinforcement learning

### The problem

Online RL interacts with the environment, so a mistaken value estimate leads to trying the action and correcting the estimate. Off-policy RL with replay still collects new data. Offline (batch) RL learns from a fixed dataset $\mathcal{D}=\lbrace(s,a,r,s')\rbrace$ collected by some behaviour policy $\mu$, with no further interaction, which is the setting of healthcare, autonomous driving logs, recommendation logs, and robotics data collected once.

**Extrapolation error.** Bootstrapped targets query $Q(s',a')$ at actions the learned policy prefers, which may never appear in the data. The critic's values there are arbitrary extrapolations, and the max (or the actor's gradient ascent) selects exactly the actions whose values are overestimated. Without new data, nothing corrects them, and the policy confidently chooses out-of-distribution actions with catastrophic results. Standard off-policy algorithms such as SAC or DQN often fail completely when trained offline on data they did not collect (Fujimoto, Meger, and Precup, 2019). Entropy maximization can make it worse, since it pushes the policy to spread mass to actions the data do not support.

**Identifiability.** If the behaviour policy never took an action in some state, the data contain no information about its consequences. No algorithm can know its value without assumptions; offline RL can only be safe by staying close to the data's support or by being pessimistic outside it. This is the same positivity requirement as in causal inference (Chapter 4): offline RL is counterfactual estimation of what would have happened under a different policy, and it fails without overlap. In a medical example, if doctors always gave a drug to the sickest patients, the data cannot reveal how the sickest patients would fare without it.

### Solution families

**Behavioural cloning** fits $\pi(a\mid s)$ to the dataset's actions by maximum likelihood, ignoring rewards. In a tabular model fitted separately at each observed state with unrestricted categorical probabilities, this assigns mass only to actions seen at that state. An approximating policy can assign mass to other actions, and an executed policy can still reach states outside the training data. Behavioural cloning is a useful baseline when the data come from a good policy. Filtered BC trains only on the best trajectories (by return), a simple improvement. For continuous actions, a Gaussian or a mixture density, diffusion, or flow-matching policy (Chapter 24) captures multimodal behaviour that a unimodal regression would average into an invalid action (averaging "swerve left" and "swerve right" gives "drive straight into the obstacle").

**Policy constraints.** Keep the learned policy close to the behaviour policy: add a KL or MMD penalty, constrain the actor to perturbations of actions sampled from a generative model of $\mu$ (BCQ), or add a BC term to TD3's actor loss (TD3+BC: maximize $\lambda Q(s,\pi(s))-(\pi(s)-a)^2$, a strikingly simple and strong method). Estimating the behaviour policy can itself be hard when the data mix many policies.

**Pessimistic values.** Conservative Q-learning (CQL; Kumar et al., 2020) adds a penalty that pushes down Q-values of actions sampled from the learned policy (or a log-sum-exp over all actions) and pushes up Q-values of dataset actions:

```math
\mathcal{L}=\alpha\thinspace \mathbb{E}_s\Big[\log\sum_a\exp Q(s,a)-\mathbb{E}_{a\sim\mathcal{D}}[Q(s,a)]\Big]+\mathcal{L}_{\text{TD}}.
```

The learned Q-function lower-bounds the true value of the learned policy in expectation, so the policy is not lured by optimistic extrapolation. Too much pessimism (large $\alpha$) reduces the method to behaviour cloning and prevents improvement on suboptimal data.

**Avoiding out-of-distribution queries entirely.** Implicit Q-learning (IQL; Kostrikov et al., 2022) never evaluates actions outside the dataset. It learns a value function as an upper expectile of $Q$ over dataset actions, approximating the max over in-support actions,

```math
\mathcal{L}_V=\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[L_2^\tau\big(Q(s,a)-V(s)\big)\big],\qquad L_2^\tau(u)=|\tau-\mathbf 1[u<0]|\thinspace u^2,
```

with $\tau$ near 1 (0.7 to 0.9), and trains $Q$ toward $r+\gamma V(s')$, which uses only $V$ at next states. The policy is then extracted by advantage-weighted regression, maximizing $`\mathbb{E}_{\mathcal{D}}\big[\exp(\beta(Q(s,a)-V(s)))\log\pi(a\mid s)\big]`$: behaviour cloning weighted toward better-than-average dataset actions. Advantage-weighted regression is the closed-form solution of a KL-constrained policy improvement step (Peng et al., 2019), the same form as the soft policy above with the behaviour policy as reference.

**Sequence modelling.** Decision Transformer (Chen et al., 2021) trains a Transformer to predict actions conditioned on the desired return-to-go, states, and past actions, and at test time conditions on a high target return. Conditioning on outcome can improve on average behaviour by selecting the actions that historically led to high returns, but it cannot stitch together parts of different trajectories into a better one as dynamic programming can, and in stochastic environments high observed returns may reflect luck rather than good actions, so return conditioning can mislead.

### Offline policy evaluation

Before deploying an offline policy, one wants to estimate its value from the same logs: off-policy evaluation. Trajectory importance sampling is unbiased with known behavior probabilities and coverage of the target trajectories. Its variance can grow exponentially with the horizon. Fitted Q evaluation repeatedly regresses a critic for the target policy. Without coverage it relies on extrapolation. Doubly robust estimators combine a model prediction with propensity-weighted corrections on observed actions. Data alone generally cannot identify unsupported action values. Offline evaluation is hard enough that offline RL in practice relies on conservative methods, small policy changes, and careful online testing.

Offline RL connects to LLM post-training: learning from logged human preferences or demonstrations without generating new samples is offline, and methods such as DPO (Chapter 36) are offline KL-regularized policy optimization on preference data.

For a concrete support check, imagine logs of one starting situation in which the old policy always chose action A and got reward 1. The proposed policy always chooses B. A world in which B gives 0 and a world in which B gives 10 produce exactly the same logs. No calculation on those logs can decide between them. A shadow policy can show how often the new system *would* choose B and whether it meets latency limits. It observes no reward for B until a setup actually takes B, or a separately validated model supplies evidence about it.

## Imitation learning

### Behavioural cloning and compounding errors

Behavioural cloning treats imitation as supervised learning of $\pi(a\mid s)$ on expert state-action pairs. Its weakness is distribution shift. The learner is trained on states the expert visits; at test time it visits the states its own actions lead to. A small error takes it slightly off the expert's distribution, into states where its training data are sparse and its errors larger, which takes it further off. Ross and Bagnell (2010) showed that if the learner makes mistakes with probability $\epsilon$ on the expert's distribution, its expected cost over a horizon $T$ can grow as $O(\epsilon T^2)$, compared with $O(\epsilon T)$ for errors that do not compound: each early mistake can cost the remaining $O(T)$ steps. A driving policy trained on human driving never sees what to do after drifting toward the lane edge, because humans rarely drift there, so it cannot recover. High validation accuracy on held-out expert data does not imply good closed-loop performance, since validation states come from the expert's distribution.

**DAgger** (dataset aggregation; Ross, Gordon, and Bagnell, 2011) fixes the distribution mismatch: run the current learner, record the states it visits, ask the expert to label the correct action in those states, add them to the dataset, and retrain. The training distribution converges toward the learner's own state distribution, and the error bound becomes linear in $T$. It requires an expert that can be queried interactively, which is often impractical (a human cannot easily label the correct steering for an arbitrary video frame) or unsafe (the learner must be allowed to drive badly); variants let the expert take over when the learner deviates beyond a threshold. Data augmentation with perturbed states and corrective labels (as in early end-to-end driving work) approximates DAgger offline.

**Modern behaviour cloning** with expressive sequence and generative policies (action chunking Transformers, diffusion policies) is strong in robotics: predicting short sequences of future actions rather than single actions reduces compounding errors and handles multimodal demonstrations.

**Learning from observation** without action labels (videos of humans) requires inferring actions, for example with an inverse dynamics model trained on the agent's own data, predicting $a_t$ from $(s_t,s_{t+1})$, which can then pseudo-label demonstration videos.

### Inverse reinforcement learning

Inverse RL infers a reward function under which the expert's behaviour is optimal, then optimizes a policy for it. A reward explains behaviour more compactly and transfers better than a copied policy, for example when the dynamics change. The problem is underdetermined: many rewards, including the zero reward, make any behaviour optimal, and potential-based shaping changes the reward without changing the optimal policy. Methods add assumptions. Feature-matching IRL (Abbeel and Ng, 2004) seeks a policy whose expected discounted feature counts match the expert's, which guarantees equal value for any reward linear in those features. Maximum-entropy IRL (Ziebart et al., 2008) models the expert as choosing trajectories with probability proportional to $\exp(R(\tau))$, resolving the ambiguity by the maximum-entropy principle (Chapter 5), and fits the reward by maximum likelihood.

**Occupancy measures and GAIL.** The discounted state-action occupancy $\rho_\pi(s,a)=(1-\gamma)\sum_t\gamma^tP(s_t=s,a_t=a)$ determines a policy's value for every reward, and matching the expert's occupancy measure is equivalent to imitation. GAIL (Ho and Ermon, 2016) does this adversarially: a discriminator distinguishes expert state-action pairs from the learner's, and the learner is trained by RL with the discriminator's output as reward, as in a GAN (Chapter 23). It avoids compounding errors because it optimizes behaviour on the learner's own distribution, but it requires environment interaction and inherits GAN instability.

Imitation and offline RL differ in their use of reward: BC ignores it, so it can only reproduce the data's quality, while offline RL uses it to improve on suboptimal data, at the risk of extrapolation.

## Model-based reinforcement learning

### Why learn a model

A model $\hat P(s'\mid s,a)$ and $\hat R(s,a)$ can generate unlimited synthetic experience and support planning, so model-based methods are usually far more sample-efficient than model-free ones. The cost is model bias: a policy optimized in an imperfect model exploits the model's errors, and errors compound over rollouts, since predicted states feed into further predictions and drift off the data distribution. A model that is 99% accurate per step can be useless after 100 steps. One-step prediction accuracy is not enough; multi-step losses, which train the model on its own rolled-out predictions, reduce compounding error, though one-step likelihood remains the principled objective under the Markov assumption. The model must also predict termination and reward, not only the next state.

### Using the model

**Dyna** (Sutton, 1991) mixes real and simulated experience: each real transition updates the model and the value function, and many simulated transitions from the model further update the value function. **MBPO** (Janner et al., 2019) generates short model rollouts (a few steps) branched from real states in the replay buffer and trains SAC on them; short rollouts keep compounding error small while still multiplying the data, and the rollout horizon can grow as the model improves.

**Planning with model-predictive control.** At each step, optimize a sequence of future actions over a horizon $H$ under the model,

```math
\max_{a_{t:t+H-1}}\ \mathbb{E}\Big[\sum_{k=0}^{H-1}\gamma^k\hat R(s_{t+k},a_{t+k})+\gamma^HV(s_{t+H})\Big],
```

execute only the first action, observe the real next state, and replan. Replanning corrects for model errors and disturbances, which is why MPC usually beats executing a long open-loop plan; a terminal value function $V$ accounts for rewards beyond the horizon. Shooting methods sample candidate action sequences. The cross-entropy method (CEM) fits a Gaussian over action sequences, samples candidates, keeps the best fraction, refits, and iterates; it is simple, parallel, and robust for moderate dimensions. Gradient-based trajectory optimization backpropagates through a differentiable model, faster in high dimensions but prone to local optima and to exploiting model errors. For linear dynamics and quadratic costs, the linear-quadratic regulator solves the problem analytically through a backward Riccati recursion, and iterative LQR applies this to linearizations of nonlinear models.

**World models.** Learning dynamics in a compact latent space handles high-dimensional observations. Dreamer (Hafner et al., 2020, 2023) learns a recurrent state-space model with stochastic and deterministic latent components from images, trained with reconstruction and KL terms (a sequential VAE), and trains an actor-critic entirely in imagined latent rollouts. MuZero (Schrittwieser et al., 2020) learns a latent model trained only to predict quantities needed for planning (rewards, values, policies), not observations, and plans with Monte Carlo tree search. JEPA-style latent world models predict future representations conditioned on actions (Chapter 25).

**Uncertainty and exploitation.** A more powerful planner exploits model errors more aggressively, so stronger optimization can make real performance worse. Ensembles of models estimate epistemic uncertainty through disagreement (PETS, MBPO), and penalizing uncertain predictions (pessimism, as in offline model-based methods such as MOPO) or sampling from the ensemble during planning reduces exploitation. Ensemble disagreement is an imperfect uncertainty measure: members trained on the same data can agree confidently and wrongly outside it.

**Known physics and sim-to-real.** When the dynamics are partly known, system identification fits physical parameters (masses, friction) instead of a black-box model. Training in simulation and transferring to reality faces the gap between them; domain randomization trains over a distribution of simulator parameters so that reality looks like one more sample, a robust-control strategy.

### Search in discrete domains

With a perfect or learned model and discrete actions, tree search can outperform the raw policy. Monte Carlo tree search builds a search tree from the current state by repeatedly selecting a path with an upper-confidence rule that balances exploiting high value estimates and exploring rarely visited actions (PUCT in AlphaZero uses the policy network as a prior), expanding a leaf, evaluating it with a value network (or a rollout), and backing the value up the path. The visit counts at the root form an improved policy, which is used as a training target for the policy network: search acts as a policy-improvement operator, and learning distils it. AlphaGo, AlphaZero, and MuZero combine these ideas. Search helps because it spends extra computation at decision time on the specific state, correcting errors of the learned policy; the same insight motivates inference-time search with language models (Chapter 36).


### Monte Carlo tree search, AlphaZero and MuZero in detail

**The four phases.** Each MCTS simulation starts at the root (the current state) and (1) **selects** children down the tree with a rule that balances value and exploration until it reaches a node with unexpanded actions; (2) **expands** one new child; (3) **evaluates** the new node, by a random rollout to the end of the game in classical MCTS or by a value network in AlphaZero; (4) **backs up** the result along the path, incrementing visit counts $N(s,a)$ and updating mean values $Q(s,a)$. After a budget of simulations, the move played is the most visited root action (visit counts are more robust than mean values, which can be high by luck for rarely visited moves).

**UCT.** Treating the choice at each node as a multi-armed bandit, UCT applies UCB1 (Chapter 31): choose $\arg\max_a\big[Q(s,a)+c\sqrt{\ln N(s)/N(s,a)}\big]$, where $N(s)$ is the node's total visits. The bonus shrinks as an action is tried and grows slowly with the parent's visits, so every action is tried infinitely often but good actions are tried far more; Kocsis and Szepesvári (2006) showed that UCT's value estimates converge to the minimax values as the number of simulations grows. In two-player zero-sum games, values are stored from the perspective of the player to move, and the backed-up value changes sign at each level (negamax).

**PUCT and AlphaZero.** AlphaZero replaces rollouts by a network $f_\theta(s)=(p,v)$ that outputs a prior policy $p$ and a value $v$, and selects with

```math
a^*=\arg\max_a\Big[Q(s,a)+c_{\text{puct}}\thinspace P(s,a)\frac{\sqrt{N(s)}}{1+N(s,a)}\Big],
```

so exploration is directed toward moves the policy network considers plausible, which matters when the branching factor is in the hundreds (Go has about 250 legal moves). Training alternates self-play and learning: each self-play move is chosen from the root visit distribution $\pi(a)\propto N(s,a)^{1/\tau}$ (with temperature $\tau$ and Dirichlet noise at the root for exploration), the game's outcome $z\in\lbrace-1,0,1\rbrace$ labels every position, and the network minimises $(z-v)^2-\pi^\top\log p+c\lVert\theta\rVert^2$. The visit distribution is a better policy than the raw prior because search has corrected it; training the network toward it is policy improvement, and training $v$ toward game outcomes is policy evaluation, a form of approximate policy iteration. AlphaGo (2016) had combined supervised learning on human games, policy-gradient self-play, a value network and rollouts; AlphaGo Zero and AlphaZero (2017) removed the human data and the rollouts and generalised to chess and shogi.

**MuZero** keeps the search but does not need the rules: it learns a representation function $h$ (observation to latent state), a dynamics function $g$ (latent state and action to next latent state and reward) and a prediction function $f$ (latent state to policy and value), and runs MCTS entirely in the learned latent space. The model is trained only to predict the quantities planning needs (rewards, values and search policies $k$ steps ahead), not to reconstruct observations, which makes it a value-equivalent model rather than a simulator. Search at decision time is the same idea as test-time compute for language models: spending extra computation on the particular state corrects the learned policy's errors (Chapter 36).

The laboratory implements UCT with random rollouts for tic-tac-toe and compares its choices with exact minimax values: in positions with a forced win or a necessary block, MCTS finds the move once it has enough simulations.

```python
import math, random
from functools import lru_cache

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]: return b[i]
    return None
def moves(b): return [i for i, c in enumerate(b) if c == "."]
def play(b, i, p): return b[:i] + p + b[i + 1:]
other = {"X": "O", "O": "X"}

@lru_cache(maxsize=None)
def minimax(b, p):
    """Value for the player to move: +1 win, 0 draw, -1 loss."""
    w = winner(b)
    if w: return 1 if w == p else -1
    if not moves(b): return 0
    return max(-minimax(play(b, i, p), other[p]) for i in moves(b))

class Node:
    def __init__(self, b, p): self.b, self.p, self.children, self.N, self.W = b, p, {}, 0, 0.0

def rollout(b, p, r):
    start = p
    while not winner(b) and moves(b):
        b = play(b, r.choice(moves(b)), p); p = other[p]
    w = winner(b)
    return 0.0 if not w else (1.0 if w == start else -1.0)   # from the perspective of the player to move at the start

def mcts(b, p, n_sim=3000, c=1.4, seed=0):
    r = random.Random(seed); root = Node(b, p)
    for _ in range(n_sim):
        node, path = root, [root]
        while not winner(node.b) and moves(node.b) and len(node.children) == len(moves(node.b)):
            node = max(node.children.values(),
                       key=lambda ch: -ch.W / ch.N + c * math.sqrt(math.log(node.N) / ch.N))  # child value is the opponent's
            path.append(node)
        if not winner(node.b) and moves(node.b):
            a = r.choice([m for m in moves(node.b) if m not in node.children])
            child = Node(play(node.b, a, node.p), other[node.p]); node.children[a] = child; path.append(child)
            node = child
        v = rollout(node.b, node.p, r) if not winner(node.b) else -1.0   # the player to move has just lost
        for n_ in reversed(path):
            n_.N += 1; n_.W += v; v = -v                    # negamax backup
    return max(root.children, key=lambda a: root.children[a].N)

positions = [("XX.OO....", "X"),      # X wins at 2
             ("XX.O.....", "O"),      # O must block at 2
             ("X...O...X", "O"),      # O must play an edge, not a corner
             ("O.X.X....", "O")]      # O must block the diagonal at 6
for b, p in positions:
    a = mcts(b, p)
    best = max(-minimax(play(b, i, p), other[p]) for i in moves(b))
    assert -minimax(play(b, a, p), other[p]) == best, (b, a)
assert minimax("." * 9, "X") == 0                              # perfect play draws
print("MCTS matches minimax-optimal moves in", len(positions), "test positions")
```

### Measure rollout error after fitting one-step motion

Suppose a learned motion model predicts the change $\Delta s=s_{t+1}-s_t$. Add that change to the current state before the next rollout step. For true dynamics that add 1 per step, take a model that predicts a change of 1.1. From state 2 its one-step prediction is 3.1 instead of 3, an error of 0.1. Starting with that predicted state, the next prediction is 4.2 instead of 4. After five steps the prediction is 7.5 and the true state is 7. Evaluating every step from the true starting state would keep reporting an error of 0.1 and miss the accumulated drift.

Compare absolute next-state and residual models on the same held-out trajectories and actions. Report error as a function of rollout horizon. In a planning loop, also measure whether replanning from the fresh observed state reduces the control error. One-step loss alone cannot answer that. When an imitation dataset contains two good paths around an obstacle, a deterministic squared-error action regressor can average them into an invalid action. Check the actual executed path or use a policy that can represent multiple action sequences when the observation cannot disambiguate them.

## Temporal abstraction, goals and successor features

Three ideas let RL agents reuse what they learn across time scales and across tasks: options, which are skills that run for many steps; goal-conditioned policies trained with hindsight relabelling; and successor features, which separate what a policy does from what it is rewarded for. Each is a standard research-interview topic and each has a short exact result worth knowing.

### Options and the semi-Markov decision process

An *option* $`o=(\mathcal{I}_o,\pi_o,\beta_o)`$ is a policy $\pi_o$ that can start in states $`\mathcal{I}_o`$ and terminates in state $s$ with probability $\beta_o(s)$ (Sutton, Precup and Singh, 1999). An agent that chooses among options faces a semi-Markov decision process: each choice lasts a random number of steps $k$. Its Bellman equation is

```math
Q(s,o)=\mathbb{E}\Big[\sum_{j=0}^{k-1}\gamma^jr_{t+j}+\gamma^k\max_{o'}Q(s_{t+k},o')\Bigm\vert s_t=s,\ o\Big],
```

with the discount $\gamma^k$ inside the expectation because the duration is random. The *option model* consists of the expected discounted reward $R(s,o)$ and the discounted transition kernel $P(s'\mid s,o)=\sum_k\gamma^k\Pr(k,s'\mid s,o)$, after which planning with options is value iteration with these models.

**Why options help.** Value information moves one option per backup instead of one step. In a corridor of 60 cells with a reward at the end, value iteration with primitive moves needs 61 sweeps to converge in the laboratory, and with options that move 10 cells it needs 7, with identical values at the option endpoints. The same compression shortens credit assignment for learning and lets exploration move far in few decisions. The cost is that the agent can be no better than the best combination of its options when it acts only through them; *intra-option* learning updates every option consistent with each primitive transition, and interrupting an option when another has higher value restores optimality.

**Where options come from.** Hand-designed skills work in robotics but do not scale. The option-critic architecture (Bacon, Harb and Precup, 2017) learns intra-option policies and termination functions end to end by policy gradient; without further pressure, learned options tend to degenerate, either terminating every step (becoming primitive actions) or never terminating (one option does everything), so a deliberation cost or regularizer on termination is used. Goal-conditioned hierarchies, in which a high-level policy emits a subgoal every $c$ steps and a low-level policy is rewarded for reaching it (feudal designs; HIRO, Nachum et al., 2018), make the interface explicit; HIRO relabels the high-level actions in its replay buffer because the low-level policy that executed them has since changed. Spectral methods derive options from the eigenvectors of the transition structure (eigenoptions; Machado et al., 2017), which point toward bottlenecks such as doorways.

### Goal-conditioned RL and hindsight relabelling

A goal-conditioned agent learns $Q(s,a,g)$ for a family of goals $g$, for example with reward $0$ when the goal is reached and $-1$ otherwise (universal value function approximators; Schaul et al., 2015). With sparse rewards a randomly initialized agent almost never reaches its goal, so it receives no learning signal.

**Hindsight experience replay** (HER; Andrychowicz et al., 2017) fixes this with a counterfactual. An episode that failed to reach $g$ did reach other states, so store each transition again with a goal replaced by a state actually achieved later in the episode ("future" relabelling) and the reward recomputed. The relabelled transitions are valid training data for an off-policy learner, because the environment's dynamics do not depend on the goal: only the reward does, and it is a known function of state and goal. The laboratory uses the bit-flipping task, where a state is a string of 7 bits, an action flips one bit, and the goal is a random target string. Tabular Q-learning with pessimistic initialization succeeds in 10 percent of the last 1,000 of 8,000 episodes without relabelling and in 59 percent with it; with function approximation that generalizes across goals, the gap is larger, as in the original paper.

**Two caveats.** First, in a stochastic environment, relabelling with the outcome that happened is a biased estimate of how reliably the action reaches that outcome: the goal was chosen after seeing that the transition led there, so lucky transitions are over-represented. Second, relabelling changes the goal distribution the agent trains on, which helps exploration but may underweight the goals that matter. The same counterfactual idea appears in supervised form: goal-conditioned imitation trains $\pi(a\mid s,g)$ on achieved outcomes, return-conditioned policies such as the Decision Transformer condition on achieved returns, and instruction relabelling for language agents rewrites a failed instruction as the instruction the agent actually completed.

### The successor representation and successor features

For a fixed policy with transition matrix $P_\pi$, the successor representation (Dayan, 1993) is the expected discounted number of future visits to each state,

```math
M=\sum_{t\ge0}\gamma^tP_\pi^t=(I-\gamma P_\pi)^{-1},\qquad V_\pi=Mr,
```

where the second identity holds because $V_\pi=r+\gamma P_\pi V_\pi$. The value of the policy under *any* reward vector is one matrix-vector product, so a change of reward needs no new learning of the dynamics. $M$ satisfies its own Bellman equation, $M(s,\cdot)=e_s+\gamma\thinspace\mathbb{E}[M(s',\cdot)]$, and can be learned by temporal differences; in the laboratory a single trajectory of 300,000 steps learns $M$ for a six-state chain to within 0.06 in every entry.

**Successor features** (Barreto et al., 2017) generalize this to large spaces. Suppose rewards are linear in features, $r(s,a)=\phi(s,a)^\top w$. Define $\psi^\pi(s,a)=\mathbb{E}^\pi\big[\sum_t\gamma^t\phi(s_t,a_t)\mid s_0=s,a_0=a\big]$. Then

```math
Q^\pi_w(s,a)=\psi^\pi(s,a)^\top w
```

for every $w$, by linearity of expectation.

**Generalized policy improvement.** Given policies $\pi_1,\ldots,\pi_n$ (for example, optimal for earlier tasks $w_1,\ldots,w_n$) and a new task $w$, act by

```math
\pi(s)=\arg\max_a\max_i\thinspace\psi^{\pi_i}(s,a)^\top w.
```

*Theorem.* $`Q^\pi_w(s,a)\ge\max_iQ^{\pi_i}_w(s,a)`$ for all $s,a$. *Proof sketch.* Let $`\bar Q=\max_iQ^{\pi_i}_w`$. For each $i$, $`Q^{\pi_i}_w=r+\gamma P\thinspace Q^{\pi_i}_w(\cdot,\pi_i)\le r+\gamma P\max_a\bar Q=T^\pi\bar Q`$, where $T^\pi$ is the Bellman operator of the greedy policy $\pi$, so $\bar Q\le T^\pi\bar Q$. Applying the monotone operator $T^\pi$ repeatedly gives $\bar Q\le(T^\pi)^k\bar Q\to Q^\pi_w$. $\square$ The new task is solved at least as well as by any old policy, without learning, and the guarantee degrades gracefully with errors in $\psi$. In the laboratory, with two policies optimal for the unit reward vectors on a random eight-state MDP and a new reward $w=(0.6,0.4)$, the GPI policy's mean value is 6.52 against 4.81 for the best old policy (it happens to equal the optimal value on this example; in general it lies between).

**Uses and limits.** Successor features underlie transfer across reward functions, zero-shot RL methods that learn representations from which a policy for any reward can be read off (forward-backward representations; Touati and Ollivier, 2021), and option discovery (the eigenvectors of $M$ are the eigenoptions above). In neuroscience, the successor representation has been proposed as a model of hippocampal place-cell activity (Stachenfeld, Botvinick and Gershman, 2017). The limits are the linearity of the reward in $\phi$, which pushes the difficulty into choosing features, and the dependence of $\psi$ on the policy, which is why GPI combines several.

### Executable checks: options, goals and successor features

```python
# Temporal abstraction and goals: the successor representation, successor features with GPI,
# options as a semi-MDP, and hindsight relabelling on the bit-flipping task.
import numpy as np
rng = np.random.default_rng(0)

# 1. Successor representation: M = (I - gamma P_pi)^(-1), V = M r for any reward r.
S, gamma = 6, 0.9
P = rng.dirichlet(np.ones(S), size=S)                       # state transitions under a fixed policy
M = np.linalg.inv(np.eye(S) - gamma * P)
for r in (rng.normal(size=S), rng.normal(size=S)):
    V_bellman = np.linalg.solve(np.eye(S) - gamma * P, r)
    assert np.allclose(M @ r, V_bellman)
Mtd = np.zeros((S, S)); s = 0                               # TD learning of M from one trajectory
for t in range(300000):
    s2 = rng.choice(S, p=P[s]); alpha = 0.05 if t < 200000 else 0.005
    Mtd[s] += alpha * (np.eye(S)[s] + gamma * Mtd[s2] - Mtd[s]); s = s2
print("successor representation: max |M_TD - M| =", np.abs(Mtd - M).max().round(3)); assert np.abs(Mtd - M).max() < 0.3

# 2. Successor features and generalized policy improvement (GPI) on a random MDP with phi in R^2.
nS, nA = 8, 3
T = rng.dirichlet(np.ones(nS) * 0.5, size=(nS, nA))        # T[s, a] = distribution of s'
phi = rng.normal(size=(nS, nA, 2))
def solve_pi(pi):                                          # successor features psi^pi(s, a) by a linear solve
    # psi(s,a) = phi(s,a) + gamma sum_s' T(s'|s,a) psi(s', pi(s'))
    n = nS * nA; A = np.eye(n)
    for s_ in range(nS):
        for a in range(nA):
            for s2 in range(nS): A[s_ * nA + a, s2 * nA + pi[s2]] -= gamma * T[s_, a, s2]
    return np.linalg.solve(A, phi.reshape(n, 2)).reshape(nS, nA, 2)
def optimal(w):                                            # value iteration for reward phi . w
    Q = np.zeros((nS, nA))
    for _ in range(2000): Q = phi @ w + gamma * T @ Q.max(1)
    return Q.argmax(1)
w1, w2, w3 = np.array([1., 0.]), np.array([0., 1.]), np.array([0.6, 0.4])
psis = [solve_pi(optimal(w)) for w in (w1, w2)]
gpi = np.max(np.stack([psi @ w3 for psi in psis]), axis=0).argmax(1)       # pi(s) = argmax_a max_i psi_i(s,a).w3
V = lambda pi: (solve_pi(pi) @ w3)[np.arange(nS), pi]
v_gpi, v_1, v_2, v_opt = V(gpi), V(optimal(w1)), V(optimal(w2)), V(optimal(w3))
print("new task: GPI value", v_gpi.mean().round(3), ">= best old policy", np.maximum(v_1, v_2).mean().round(3),
      "; optimal", v_opt.mean().round(3))
assert np.all(v_gpi >= np.maximum(v_1, v_2) - 1e-9) and np.all(v_gpi <= v_opt + 1e-9)

# 3. Options in a corridor: value iteration over primitive actions vs over "move 10 cells" options.
N, g = 60, 0.99
def vi_iterations(step, tol=1e-6):                          # deterministic moves right by `step` (an option of length step)
    V = np.zeros(N + 1); it = 0
    while True:
        it += 1; Vn = V.copy()
        for s_ in range(N):
            s2 = min(N, s_ + step); k = s2 - s_
            reward = g ** (k - 1) if s2 == N else 0.          # reward 1 on reaching the end, discounted inside the option
            Vn[s_] = reward + (g ** k) * (V[s2] if s2 < N else 0.)
        if np.abs(Vn - V).max() < tol: return it, Vn
        V = Vn
it_p, Vp = vi_iterations(1); it_o, Vo = vi_iterations(10)
print(f"corridor of {N}: value iteration needs {it_p} sweeps with primitives, {it_o} with 10-step options; values agree:",
      np.allclose(Vp[::10], Vo[::10]))
assert it_o < it_p / 5 and np.allclose(Vp[::10], Vo[::10])

# 4. Hindsight experience replay on bit flipping (Andrychowicz et al., 2017), tabular goal-conditioned Q-learning.
#    Relabelling uses the "future" strategy: states reached later in the same episode become extra goals.
def bitflip(her, n=7, episodes=8000, seed=0, k_future=4):
    r = np.random.default_rng(seed); Q = np.full((2 ** n, 2 ** n, n), -10.); succ = []   # pessimistic: no optimism-driven exploration
    for ep in range(episodes):
        s, goal = r.integers(2 ** n), r.integers(2 ** n); traj = []
        for t in range(n):
            a = r.integers(n) if r.random() < 0.2 else Q[s, goal].argmax()
            s2 = s ^ (1 << a); traj.append((s, a, s2)); s = s2
            if s == goal: break
        succ.append(s == goal)
        for i, (s_, a, s2) in enumerate(traj):
            goals = [goal] + ([traj[j][2] for j in r.integers(i, len(traj), k_future)] if her else [])
            for gl in goals:
                rew = 0. if s2 == gl else -1.
                target = rew + (0. if s2 == gl else 0.98 * Q[s2, gl].max())
                Q[s_, gl, a] += 0.5 * (target - Q[s_, gl, a])
    return np.mean(succ[-1000:])
plain, her = bitflip(False), bitflip(True)
print(f"bit flipping, 7 bits: success over the last 1000 episodes without HER {plain:.2f}, with HER {her:.2f}")
assert her > plain + 0.25
```

## Reward hacking and Goodhart's law

An agent optimizes the reward it is given, not the designer's intent. When the reward is an imperfect proxy, strong optimization finds behaviours that score highly while missing the intended goal: a boat-racing agent circling to collect respawning bonuses instead of finishing, a cleaning robot that hides messes from its camera, or a language model producing long, confident, sycophantic answers that a reward model rates highly. This is Goodhart's law in RL. Mitigations include better reward specification, potential-based shaping that cannot change optimal policies, regularizing toward a trusted reference policy (KL penalties), pessimism toward uncertain rewards (ensembles of reward models), adversarial evaluation, and human oversight of samples. A strong reward model can still yield a bad policy, because the policy is optimized precisely toward the reward model's errors (Chapter 36).

## Choosing a method

PPO suits on-policy settings with cheap simulation, discrete or continuous actions, large-scale parallel environments, and LLM fine-tuning, where stability matters more than sample efficiency. SAC and TD3 suit continuous control when samples are expensive and off-policy reuse matters; TD3 can be better when entropy does not help. DQN and its extensions suit discrete actions with off-policy data. Behavioural cloning suits high-quality demonstrations without reward. Offline RL suits logged data of mixed quality with rewards, where some improvement over the data is wanted without online risk. Model-based methods suit expensive real-world interaction, known or learnable dynamics, and settings where planning at decision time is affordable. These axes are orthogonal: a method can be model-based and off-policy, imitation can be combined with RL fine-tuning, and offline pretraining can be followed by online fine-tuning.

## Offline reasoning: support, identification, and extrapolation

### Derive the importance ratio for an entire trajectory

Let a behavior policy $\mu$ generate trajectories and let $\pi$ be the target policy in the same environment. If every target-supported action has positive behavior probability at the relevant histories, the trajectory density ratio is

```math
W(\tau)=\frac{p_\pi(\tau)}{p_\mu(\tau)}
=\prod_{t=0}^{H-1}\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)}.
```

The environment transition probabilities cancel. Therefore $`\mathbb{E}_\mu[W R]=\mathbb{E}_\pi[R]`$, assuming integrability. The cancellation does not remove the support requirement. If a behavior policy never takes a target action in a state that matters, no reweighting of those logs can nonparametrically reveal that action's outcome. A learned dynamics or reward model may extrapolate, but its answer then relies on model assumptions.

Even with support, products can have enormous variance. In a simple independent-step construction where each ratio has mean one and second moment $c>1$, the second moment of the product is $c^H$. Unbiasedness does not imply a usable estimate at feasible sample sizes. Per-decision importance sampling applies only the prefix ratio to each reward and removes irrelevant future factors. Self-normalization divides by the weight sum and can stabilize the estimate, but introduces finite-sample bias. Weight clipping also trades variance for bias. Report weight concentration, effective sample size, and sensitivity to clipping, rather than only the final mean.

### Doubly robust estimation is not doubly assumption-free

In a contextual bandit, let $q(x,a)$ estimate mean reward and $v_q(x)=\sum_a\pi(a\mid x)q(x,a)$. The doubly robust estimate is

```math
\hat V_{\mathrm{DR}}=\frac1n\sum_i\left[
v_q(x_i)+\frac{\pi(a_i\mid x_i)}{\hat\mu(a_i\mid x_i)}
(r_i-q(x_i,a_i))\right].
```

If $\hat\mu=\mu$, the expected correction equals the target-weighted reward-model error, canceling it. If $q$ is the true conditional reward mean, the residual has conditional mean zero even if the estimated propensity is wrong, provided the ratio is well defined. With flexible nuisance models learned from the same observations, sample splitting or cross-fitting controls the dependence that a naive plug-in proof ignores. Both cases still need consistency of the recorded context/action/reward process and suitable support. Sequential doubly robust methods add value and Q terms over time; the single-step formula cannot simply be applied independently to dependent trajectory rows and called a full policy evaluator.

### Why offline Q-learning can invent value

An ordinary Bellman target maximizes over actions: $r+\gamma\max_aQ(s',a)$. In offline data, some actions have little or no supervision. A positive approximation error on such an action can win the maximum, enter the target for a well-observed action, and propagate backward. The dataset need not contain any trajectory achieving the invented value. Restricting the policy near the behavior distribution, penalizing unsupported Q values, or avoiding explicit maximization over unseen actions addresses different parts of this mechanism.

CQL includes a penalty resembling $`\log\sum_a e^{Q(s,a)}-\mathbb{E}_{a\sim\mathcal D}[Q(s,a)]`$, discouraging high values broadly while retaining support for data actions. Its useful guarantees require specific assumptions and objective details; "conservative" does not mean every learned prediction is a valid lower confidence bound. IQL fits an expectile value from dataset action values and extracts a policy by advantage-weighted behavior cloning, avoiding an explicit maximization over arbitrary actions during its value fit. It can still fail when the data lack the required behavior or when its function approximator is wrong.

### Behavior cloning: error compounding and multimodality

A rough worst-case argument gives the familiar quadratic-horizon loss: a per-step mistake probability of $\epsilon$ under expert states yields probability at most $t\epsilon$ of having departed from the expert trajectory by time $t$, and summing bounded per-step losses gives $O(H^2\epsilon)$. This is an upper-bound argument under stated loss and distribution assumptions, not a prediction that every cloning learner suffers exactly quadratic error. DAgger collects labels on learner-visited states, aligning the supervised training distribution with the policy's induced distribution and allowing stronger regret-based guarantees when expert queries and learning conditions hold.

Separately, squared-error cloning of equally likely left and right actions predicts their average. If the two valid maneuvers go around an obstacle, the average can collide with it. A multimodal policy, action-chunk model, diffusion policy, or task-conditioning signal can represent the alternatives. More demonstrations do not fix a misspecified unimodal output objective: they can make its unsafe conditional-mean prediction more precise. Test multi-step closed-loop behavior rather than only one-step action MSE.

### Laboratory: support and doubly robust cancellation

```python
def offline_depth_checks():
    import numpy as np
    mu = np.array([0.8, 0.2])
    pi = np.array([0.3, 0.7])
    reward = np.array([1., 4.])
    q_wrong = np.array([2., -1.])
    exact = pi @ reward
    dr_correct_propensity = pi @ q_wrong + mu @ ((pi/mu)*(reward-q_wrong))
    assert np.isclose(dr_correct_propensity, exact)
    wrong_propensity = np.array([0.5, 0.5])
    dr_correct_reward = pi @ reward + mu @ ((pi/wrong_propensity)*(reward-reward))
    assert np.isclose(dr_correct_reward, exact)
    second_moment = mu @ ((pi/mu)**2)
    assert second_moment > 1
    assert np.isclose(second_moment**4, np.prod([second_moment]*4))
    actions = np.array([-1., 1.])
    assert np.isclose(actions.mean(), 0)
    assert np.all(np.abs(actions) == 1)
    print("offline depth: DR cancellation, ratio variance, multimodal mean passed")
offline_depth_checks()
```

## Theory in depth: guarantees for continuous control, offline RL, imitation and models

The sections above describe the algorithms and their failure modes. This section supplies the results an expert is expected to derive or state precisely: the deterministic policy-gradient theorem and soft policy iteration, the theory of pessimism in offline RL and the lower bounds that limit it, the exact conservatism of CQL, the horizon dependence of imitation, maximum-entropy IRL as feature matching, the Riccati recursion of LQR, and the error bound behind short model rollouts. It ends with the 2023–2025 offline and model-based results. Laboratories use their own generators and names prefixed `t30_`.

### The deterministic policy gradient and soft policy iteration

**Theorem (Silver et al., 2014).** For a deterministic policy $a=\mu_\theta(s)$ in an MDP whose transition density and reward are differentiable in the action,

```math
\nabla_\theta J=\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d^\mu}\Big[\nabla_\theta\mu_\theta(s)\thinspace\nabla_aQ^\mu(s,a)\big\vert_{a=\mu_\theta(s)}\Big].
```

*Proof.* $V^\mu(s)=Q^\mu(s,\mu_\theta(s))$ and $Q^\mu(s,a)=r(s,a)+\gamma\int P(s'\mid s,a)V^\mu(s')ds'$. Differentiating, $\nabla_\theta V^\mu(s)=\nabla_\theta\mu_\theta(s)\nabla_aQ^\mu(s,a)\vert_{a=\mu(s)}+\gamma\int P(s'\mid s,\mu(s))\nabla_\theta V^\mu(s')ds'$, where the first term collects every dependence on $\theta$ through the current action (in the reward and in the transition density) and the second the dependence through the next state's value. As in the stochastic theorem (Chapter 29), this is a Bellman equation for $\nabla V$, and unrolling it gives the occupancy-weighted sum. $\square$ Silver et al. also showed that the stochastic policy gradient of $\pi=\mathcal N(\mu_\theta(s),\sigma^2)$ converges to this expression as $\sigma\to0$, which is the formal link between the two families; the variance argument of Chapter 29's Q6 is why the deterministic form is preferred when $\nabla_aQ$ is available.

**Soft policy iteration** (Haarnoja et al., 2018). For the entropy-regularized objective, the soft Bellman operator $T^\pi Q=r+\gamma P\thinspace\mathbb E_{a'\sim\pi}[Q(s',a')-\alpha\log\pi(a'\mid s')]$ is a $\gamma$-contraction, so policy evaluation converges. *Soft policy improvement:* if $\pi_{\mathrm{new}}(\cdot\mid s)\propto\exp(Q^{\pi_{\mathrm{old}}}(s,\cdot)/\alpha)$, then $Q^{\pi_{\mathrm{new}}}\ge Q^{\pi_{\mathrm{old}}}$. *Proof.* By the Gibbs variational principle derived earlier, $\pi_{\mathrm{new}}$ maximizes $\mathbb E_\pi[Q^{\mathrm{old}}-\alpha\log\pi]$, so $\mathbb E_{\pi_{\mathrm{new}}}[Q^{\mathrm{old}}-\alpha\log\pi_{\mathrm{new}}]\ge\mathbb E_{\pi_{\mathrm{old}}}[Q^{\mathrm{old}}-\alpha\log\pi_{\mathrm{old}}]=V^{\mathrm{old}}$. Substituting this inequality into the soft Bellman equation of $Q^{\mathrm{old}}$ repeatedly, as in the policy improvement theorem, gives $Q^{\mathrm{old}}\le Q^{\mathrm{new}}$. $\square$ Iterating evaluation and improvement converges to the soft-optimal policy in the tabular case. SAC is the approximate, sampled version: one gradient step on the critic and one on the actor's KL objective instead of exact evaluation and exact improvement.

The laboratory checks both. On an MDP with six states and a scalar action that shifts the transition logits and enters a concave reward, the deterministic policy gradient computed from the occupancy and $\partial Q/\partial a$ matches finite differences of $J$ to $1.6\times10^{-8}$. Soft policy iteration on an 8-state, 4-action MDP with $\alpha=0.5$ increases the soft values monotonically in every state, and its distance to the soft optimum computed by soft value iteration is $3.10$, $4.88\times10^{-2}$, $1.24\times10^{-5}$ and $5.93\times10^{-13}$ after zero to three iterations: like policy iteration in Chapter 27, it converges in a handful of steps.

```python
# The deterministic policy-gradient theorem, and monotone soft policy iteration.
import numpy as np
def t30_dpg_checks():
    r = np.random.default_rng(3001); S, g = 6, 0.9
    W = r.normal(size=(S, S)); U = r.normal(size=(S, S)); c = r.normal(size=S); mu0 = r.dirichlet(np.ones(S))
    def P(s, a): z = W[s] + a * U[s]; z = np.exp(z - z.max()); return z / z.sum()   # transitions smooth in the action
    def rew(s, a): return c[s] * a - 0.5 * a * a                                   # concave reward in a scalar action
    def J(th):
        Pm = np.array([P(s, th[s]) for s in range(S)]); rv = np.array([rew(s, th[s]) for s in range(S)])
        V = np.linalg.solve(np.eye(S) - g * Pm, rv); return mu0 @ V, V, Pm
    th = r.normal(size=S); J0, V, Pm = J(th); h = 1e-6
    d = (1 - g) * mu0 @ np.linalg.inv(np.eye(S) - g * Pm)
    Q = lambda s, a: rew(s, a) + g * P(s, a) @ V
    dQda = np.array([(Q(s, th[s] + h) - Q(s, th[s] - h)) / (2 * h) for s in range(S)])
    dpg = d * dQda / (1 - g)                                                      # mu_theta(s) = theta_s, so grad mu = I
    fd = np.array([(J(th + h * np.eye(S)[s])[0] - J(th - h * np.eye(S)[s])[0]) / (2 * h) for s in range(S)])
    return np.abs(dpg - fd).max()
def t30_soft_pi_checks():
    r = np.random.default_rng(3002); S, A, g, alpha = 8, 4, 0.9, 0.5
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A))
    def soft_eval(pi):                                                          # soft Q of pi
        Pp = np.einsum('sa,sat->st', pi, P); ent = -(pi * np.log(pi)).sum(1)
        V = np.linalg.solve(np.eye(S) - g * Pp, (pi * R).sum(1) + alpha * ent); return R + g * P @ V, V
    pi = r.dirichlet(np.ones(A), size=S); hist = []; monotone = True
    for it in range(30):
        Q, V = soft_eval(pi); hist.append(V.copy())
        if it and (hist[-1] < hist[-2] - 1e-12).any(): monotone = False
        z = np.exp((Q - Q.max(1, keepdims=True)) / alpha); pi = z / z.sum(1, keepdims=True)  # pi <- exp(Q / alpha) / Z
    Vs = np.zeros(S)                                                            # soft value iteration for the soft optimum
    for _ in range(3000): Vs = alpha * np.log(np.exp((R + g * P @ Vs) / alpha).sum(1))
    return monotone, np.abs(hist[-1] - Vs).max(), [np.abs(h - Vs).max() for h in hist[:6]]
t30_dpg_err = t30_dpg_checks()
t30_mono, t30_soft_err, t30_soft_hist = t30_soft_pi_checks()
print("deterministic policy gradient vs finite differences: %.1e" % t30_dpg_err)
print("soft policy iteration: values monotone %s; distance to the soft optimum after 0-5 iterations: %s; after 30: %.1e"
      % (t30_mono, " / ".join("%.2e" % x for x in t30_soft_hist), t30_soft_err))
assert t30_dpg_err < 1e-6 and t30_mono and t30_soft_err < 1e-10
```

### Offline RL: coverage, pessimism and lower bounds

Offline guarantees are stated in terms of how well the data distribution $\mu$ covers the state–action distributions of policies. The classical assumption is *all-policy concentrability*, $C=\max_\pi\Vert d^\pi/\mu\Vert_\infty< \infty$: the data cover everything any policy might do. It is what fitted Q iteration needs (Chapter 28) and it is rarely true of logged data. Pessimism needs much less. *Single-policy concentrability*, $C^\ast=\Vert d^{\pi^\ast}/\mu\Vert_\infty$, asks only that the data cover what one good policy does.

**Pessimism in a bandit, with proof.** Let arm $a$ have $n_a$ logged pulls, empirical mean $\hat\mu_a$ and confidence width $b_a=\sqrt{\log(2K/\delta)/(2n_a)}$ for rewards in $[0,1]$. The lower-confidence-bound rule picks $\hat a=\arg\max_a(\hat\mu_a-b_a)$. On the event that every interval holds, which has probability at least $1-\delta$ by Hoeffding and a union bound,

```math
\mu_{a^\ast}-\mu_{\hat a}\le\mu_{a^\ast}-(\hat\mu_{\hat a}-b_{\hat a})\le\mu_{a^\ast}-(\hat\mu_{a^\ast}-b_{a^\ast})\le2b_{a^\ast}.
```

The bound depends only on the number of pulls of the *optimal* arm: if the logging policy took the best action often, the learner is safe whatever happened to the others. The greedy rule $\arg\max\hat\mu_a$ has no such guarantee, because a rarely sampled arm can have a high empirical mean by luck; and the optimistic rule $\arg\max(\hat\mu_a+b_a)$, right for online exploration, is wrong offline, because it prefers exactly the poorly covered arms and cannot then collect data to correct itself. Rashidinejad et al. (2021) showed that LCB is near minimax optimal across data compositions, with a faster $1/N$ rate for nearly expert data instead of the usual $1/\sqrt N$, and so interpolates between imitation and offline RL (abstract read).

**In MDPs.** Pessimistic value iteration (PEVI; Jin, Yang and Wang, 2021) subtracts an uncertainty quantifier $\Gamma_h(s,a)$ from each Bellman backup, the mirror image of an exploration bonus, and proves a data-dependent suboptimality bound of the form $2\sum_h\mathbb E_{\pi^\ast}[\Gamma_h(s_h,a_h)]$, which depends only on how uncertain the data leave the optimal policy's own trajectories; for linear MDPs it matches the lower bound up to dimension and horizon factors (abstract read; the bound's form is stated from the paper). Xie et al. (2021) implement pessimism over the set of functions consistent with the Bellman equations rather than pointwise, which needs only Bellman completeness. The limits are sharp. Wang, Foster and Kakade (2020) proved that even when the value function of every policy is linear in known features and the data cover all feature directions under a strong spectral condition, evaluating any policy requires a number of samples exponential in the horizon; sample-efficient offline evaluation needs either low distribution shift or much stronger representation assumptions (abstract read). Offline RL's difficulty is therefore not only an algorithmic one.

The laboratory logs data from a 10-armed Bernoulli bandit whose best arm has mean $0.6$, with the logging policy giving that arm a share of 2, 10, 50 or 90 percent, and compares four rules over 2,000 datasets. With nearly expert data (share 0.9, $N=1{,}000$) LCB and behaviour cloning have suboptimality $0.000$, while the greedy rule loses $0.098$ and the optimistic rule $0.170$, by selecting rarely logged arms with lucky means. With the best arm rarely logged (share 0.02), LCB loses $0.098$ at $N=1{,}000$; the optimistic rule happens to do best ($0.001$) because in this construction the rarely logged arm *is* the best one, which is luck that offline data cannot confirm. The LCB guarantee $\mu_{a^\ast}-\mu_{\hat a}\le2b_{a^\ast}$ was violated in none of the 16,000 datasets.

```python
# Offline bandits: greedy, optimistic, pessimistic (LCB) and behaviour-cloning choices from logged data.
import numpy as np
def t30_offline_bandit_checks():
    r = np.random.default_rng(3003); K, delta = 10, 0.1
    mu = np.r_[0.6, r.uniform(0.2, 0.55, K - 1)]                  # arm 0 is optimal
    res = {}
    for m in (0.02, 0.1, 0.5, 0.9):                               # behaviour probability of the optimal arm
        beh = np.r_[m, np.full(K - 1, (1 - m) / (K - 1))]
        for N in (100, 1000):
            sub = {k: [] for k in ("greedy", "UCB", "LCB", "BC")}; viol = 0
            for rep in range(2000):
                n = r.multinomial(N, beh); s = r.binomial(n, mu)
                seen = n > 0; mhat = np.where(seen, s / np.maximum(n, 1), 0.0)
                b = np.where(seen, np.sqrt(np.log(2 * K / delta) / (2 * np.maximum(n, 1))), np.inf)
                choice = {"greedy": np.argmax(np.where(seen, mhat, -np.inf)),
                          "UCB": np.argmax(mhat + b),              # optimism picks unseen or rarely seen arms
                          "LCB": np.argmax(np.where(seen, mhat - b, -np.inf)),
                          "BC": np.argmax(n)}
                for k, a in choice.items(): sub[k].append(mu[0] - mu[a])
                if mu[0] - mu[choice["LCB"]] > 2 * b[0]: viol += 1   # guarantee: subopt <= 2 b(a*) w.p. >= 1 - delta
            res[(m, N)] = ({k: np.mean(v) for k, v in sub.items()}, viol / 2000)
    return res
for (m, N), (sub, viol) in t30_offline_bandit_checks().items():
    print("optimal-arm share %.2f, N=%4d: mean suboptimality %s; LCB bound violated in %.3f of datasets"
          % (m, N, ", ".join("%s %.3f" % kv for kv in sub.items()), viol))
```

### What CQL's penalty does, exactly

In the tabular case, minimizing CQL's objective for policy evaluation, $\alpha\big(\mathbb E_{s\sim\mathcal D,a\sim\pi}Q-\mathbb E_{s\sim\mathcal D,a\sim\pi_\beta}Q\big)+\frac12\mathbb E_{(s,a)\sim\mathcal D}\big[(Q-T^\pi Q_k)^2\big]$, over each entry $Q(s,a)$ gives the update (Kumar et al., 2020)

```math
Q_{k+1}(s,a)=(T^\pi Q_k)(s,a)-\alpha\Big(\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}-1\Big),
```

obtained by setting the derivative $\alpha d(s)(\pi-\pi_\beta)+d(s)\pi_\beta(Q-T^\pi Q_k)$ to zero. Taking the expectation over $a\sim\pi$, the penalty becomes $\alpha\big(\sum_a\pi^2/\pi_\beta-1\big)=\alpha\thinspace\chi^2(\pi\Vert\pi_\beta)(s)$, so the fixed point's values are

```math
\hat V=V^\pi-\alpha\thinspace(I-\gamma P_\pi)^{-1}\chi^2(\pi\Vert\pi_\beta).
```

The learned value underestimates the true value of $\pi$ by an amount that is zero when $\pi=\pi_\beta$ and grows with the chi-squared divergence from the behaviour policy, compounded over the horizon. This is the precise sense of "conservative": the penalty is a divergence regularizer on the policy expressed through values, so policy improvement against $\hat Q$ trades return against distance from the data. It is not a pointwise lower bound: for actions with $\pi(a\mid s)< \pi_\beta(a\mid s)$ the local term $-\alpha(\pi/\pi_\beta-1)$ is positive, and only the propagated underestimate of the next state's value keeps $\hat Q(s,a)$ below $Q^\pi(s,a)$ (Kumar et al. give a variant with a pointwise bound). With function approximation and sampling, the paper's guarantees add conditions on $\alpha$ relative to the estimation error.

The laboratory iterates the update on a 6-state, 3-action MDP with $\alpha=0.1$. The fixed point matches the formula to $1.4\times10^{-15}$. For a target equal to the behaviour policy the underestimate is zero; for an even mixture of behaviour and a nearly greedy policy (mean $\chi^2$ of $1.36$) it lies between $1.652$ and $2.209$ across states; for 90 percent greedy (mean $\chi^2$ $5.55$) between $5.296$ and $6.883$. In this example no state–action pair is over-estimated, because the propagated underestimate exceeds the local bonus, which is at most $\alpha=0.1$.

```python
# Conservative Q-learning in a tabular MDP: the fixed point lowers V^pi by alpha (I - g P_pi)^{-1} chi^2(pi || pi_beta).
import numpy as np
def t30_cql_checks():
    r = np.random.default_rng(3004); S, A, g, alpha = 6, 3, 0.9, 0.1
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A))
    beta = r.dirichlet(np.ones(A) * 2, size=S)                     # behaviour policy
    out = []
    for mix in (0.0, 0.5, 0.9):                                    # target policy moves away from the behaviour policy
        greedy = np.eye(A)[r.integers(0, A, S)] * 0.97 + 0.01
        pi = (1 - mix) * beta + mix * greedy
        Pp = np.einsum('sa,sat->st', pi, P)
        Q = np.zeros((S, A))
        for _ in range(3000):                                      # CQL evaluation update: Q <- B^pi Q - alpha (pi/beta - 1)
            Q = R + g * P @ (pi * Q).sum(1) - alpha * (pi / beta - 1)
        Vtrue = np.linalg.solve(np.eye(S) - g * Pp, (pi * R).sum(1)); Qtrue = R + g * P @ Vtrue
        chi2 = (pi ** 2 / beta).sum(1) - 1
        Vpred = Vtrue - alpha * np.linalg.solve(np.eye(S) - g * Pp, chi2)
        Vhat = (pi * Q).sum(1)
        over = (Q > Qtrue + 1e-12).mean()                          # pairs whose Q is over-estimated
        out.append((mix, np.abs(Vhat - Vpred).max(), (Vtrue - Vhat).min(), (Vtrue - Vhat).max(), chi2.mean(), over))
    return out
for mix, err, lo, hi, chi, over in t30_cql_checks():
    print("target = %.1f greedy + %.1f behaviour: |V_CQL - formula| = %.1e, underestimate of V^pi from %.3f to %.3f (mean chi^2 %.2f); fraction of (s,a) with Q over-estimated %.2f"
          % (mix, 1 - mix, err, round(lo, 3) + 0.0, round(hi, 3) + 0.0, abs(chi), over))
```

### How errors in imitation scale with the horizon

**Behaviour cloning's quadratic bound (Ross and Bagnell, 2010), with proof.** Consider an episodic task of horizon $H$ with per-step costs in $[0,1]$, and suppose the learned policy disagrees with the expert with probability at most $\varepsilon$ on states drawn from the expert's state distribution at each step. Couple the learner and the expert so that they act identically until the learner first disagrees. Before that time the learner's state has the expert's distribution, so by a union bound the probability that a disagreement has occurred by step $t$ is at most $t\varepsilon$. Once it has, the cost per step is at most 1. Hence the learner's expected extra cost is at most $\sum_{t=1}^Ht\varepsilon\le\varepsilon H^2$. $\square$ The bound is tight in the worst case (an error that leads to a state from which no recovery is possible), which is what the implementation laboratory's compounding simulation measures.

**DAgger (Ross, Gordon and Bagnell, 2011).** Training on states visited by the learner itself turns imitation into online learning: at iteration $i$ the loss is the disagreement with the expert under the current policy's state distribution. A no-regret online learner achieves an average loss $\varepsilon_N$ that converges to the best loss in the class, and the resulting policy's extra cost is of order $uH\varepsilon_N$, where $u$ bounds how much one deviation costs when the expert takes over afterwards (a *recoverability* constant). The improvement from $H^2$ to $H$ is bought with interactive expert queries and recoverability.

**What is known now.** Rajaraman et al. (2020) showed for tabular episodic MDPs that the policy that copies the expert where it has data has suboptimality of order $\vert S\vert H^2\log N/N$ from $N$ expert trajectories, and that $\vert S\vert H^2/N$ is a lower bound even for deterministic experts and even if the learner may query the expert at visited states; knowing the transitions improves the rate by at least a factor $\sqrt H$ (abstract read). Foster, Block and Misra (2024) revisited behaviour cloning with the *logarithmic loss* and general policy classes: the sample complexity can be horizon-independent when the range of cumulative payoffs and a supervised-learning complexity of the class are controlled, linear dependence on the horizon is achievable offline under dense rewards for deterministic stationary policies, and online interaction cannot improve on log-loss behaviour cloning without further assumptions, even in benign MDPs (abstract read). The practical reading is that the "$`H^2`$ of behaviour cloning" is a worst-case statement about a 0-1 imitation loss; with log-loss training of an expressive, well-specified policy class, the gap between offline cloning and interactive imitation is smaller than the classical bound suggests, which is consistent with the strength of large-scale cloning in robotics and with next-token prediction in language models.

### Maximum-entropy IRL is feature matching

With deterministic dynamics and a reward linear in features, $R_w(\tau)=w^\top f(\tau)$ with $f(\tau)=\sum_t\phi(s_t)$, maximum-entropy IRL (Ziebart et al., 2008) models the expert as $p_w(\tau)=\exp(w^\top f(\tau))/Z(w)$ over feasible trajectories. The log-likelihood of demonstrations $\tau_1,\ldots,\tau_N$ is

```math
\ell(w)=w^\top\bar f_{\mathrm{data}}-\log Z(w),\qquad\nabla\ell(w)=\bar f_{\mathrm{data}}-\mathbb E_{p_w}[f(\tau)],
```

because $\nabla\log Z=\mathbb E_{p_w}[f]$. The log-partition function is convex, so $\ell$ is concave, and its maximizer matches the expected features of the model to those of the data. Conversely, among all distributions over trajectories whose expected features equal the data's, the one with maximal entropy is of this exponential form (the maximum-entropy principle of Chapter 5, with $w$ as Lagrange multipliers). Matching feature expectations guarantees equal value for every reward linear in the features, which is the guarantee of Abbeel and Ng (2004), and the maximum-entropy choice resolves the remaining ambiguity. With stochastic dynamics the trajectory distribution must include the transition probabilities, which leads to the soft Bellman recursion (maximum causal entropy; Ziebart et al., 2010). GAIL (Ho and Ermon, 2016) generalizes the same structure: running RL on the reward recovered by IRL with a convex regularizer $\psi$ on rewards is equivalent to $\min_\pi-H(\pi)+\psi^\ast(\rho_\pi-\rho_E)$, a regularized matching of occupancy measures, and a particular $\psi$ gives the Jensen–Shannon divergence optimized by a discriminator. The reward itself remains non-identifiable: only its equivalence class under potential shaping and similar transformations is determined by optimal behaviour, a point developed formally by Cao, Cohen and Szpruch (2021) and Skalse et al. (2023).

The laboratory enumerates all 256 four-step trajectories on a 3×3 grid, draws 2,000 demonstrations from a maximum-entropy model with reward weights $(1.5,0.5,-1.0)$ on three state features, and fits $w$ by gradient ascent. The fitted model matches the data's feature expectations to $1.1\times10^{-15}$, the recovered weights are $(1.56,0.60,-1.00)$, and their log-likelihood exceeds that of the true weights by $0.0027$ per trajectory, as expected of a maximum-likelihood estimate on a finite sample.

```python
# Maximum-entropy IRL on enumerated trajectories: maximum likelihood is feature matching.
import numpy as np, itertools
def t30_maxent_irl_checks():
    r = np.random.default_rng(3005); n, H = 3, 4
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    def phi(s):                                                    # state features: at goal corner, on the centre, on the top row
        return np.array([s == (2, 2), s == (1, 1), s[0] == 0], float)
    feats = []
    for seq in itertools.product(range(4), repeat=H):              # deterministic dynamics: 256 trajectories from (0, 0)
        s, f = (0, 0), np.zeros(3)
        for a in seq:
            s = (min(max(s[0] + moves[a][0], 0), n - 1), min(max(s[1] + moves[a][1], 0), n - 1)); f += phi(s)
        feats.append(f)
    F = np.array(feats); w_true = np.array([1.5, 0.5, -1.0])
    def dist(w): z = F @ w; p = np.exp(z - z.max()); return p / p.sum()
    data = r.choice(len(F), size=2000, p=dist(w_true)); f_data = F[data].mean(0)
    w = np.zeros(3)
    for _ in range(5000): w += 0.1 * (f_data - dist(w) @ F)          # gradient of the log-likelihood
    ll = lambda w: np.mean(np.log(dist(w)[data]))
    return np.abs(f_data - dist(w) @ F).max(), w, w_true, ll(w) - ll(w_true)
t30_fm, t30_w, t30_wt, t30_ll = t30_maxent_irl_checks()
print("feature-matching gap %.1e; recovered w %s vs true %s; log-likelihood gain over the true w %.4f" % (t30_fm, np.round(t30_w, 2), t30_wt, t30_ll))
assert t30_fm < 1e-6 and t30_ll >= 0
```

### Linear-quadratic control and the Riccati recursion

For linear dynamics $x_{t+1}=Ax_t+Bu_t+w_t$ with zero-mean noise of covariance $W$, and cost $\sum_{t< H}(x_t^\top Qx_t+u_t^\top Ru_t)+x_H^\top Qx_H$ with $Q\succeq0$ and $R\succ0$, the cost-to-go is quadratic, $V_t(x)=x^\top P_tx+c_t$. *Derivation.* Assume it for $t+1$. Then

```math
V_t(x)=\min_u\Big[x^\top Qx+u^\top Ru+(Ax+Bu)^\top P_{t+1}(Ax+Bu)+\mathrm{tr}(P_{t+1}W)+c_{t+1}\Big],
```

because the cross term with $w_t$ has zero mean. The bracket is a convex quadratic in $u$, minimized at $u=K_tx$ with

```math
K_t=-(R+B^\top P_{t+1}B)^{-1}B^\top P_{t+1}A,\qquad P_t=Q+A^\top P_{t+1}A+A^\top P_{t+1}BK_t,
```

and $c_t=c_{t+1}+\mathrm{tr}(P_{t+1}W)$, starting from $P_H=Q$. $\square$ Two facts follow. The optimal gains do not depend on $W$: the controller is the same as for the noise-free problem (certainty equivalence), and noise only adds the constant $\sum_t\mathrm{tr}(P_{t+1}W)$. As $H\to\infty$ with $(A,B)$ stabilizable, $P_t$ converges to the solution of the algebraic Riccati equation and the gain to a stationary one. Iterative LQR applies the recursion to a local linear-quadratic expansion of a nonlinear model and iterates. When $A$ and $B$ must be learned, certainty-equivalent control with the estimated model is a strong baseline; regret and sample-complexity analyses of learning LQR (for example Dean et al., 2020; Simchowitz and Foster, 2020) quantify how much exploration noise is needed, and are cited here without derivation.

The laboratory solves a 30-step problem for a perturbed double integrator. The Riccati cost-to-go from $x_0=(1,-0.5)$ is $11.116997$, equal to the direct minimization of the stacked quadratic over all 30 controls. With noise covariance $0.01I$, 20,000 simulated rollouts of the same gains cost $16.0293\pm0.0393$, against the predicted $x_0^\top P_0x_0+\sum_t\mathrm{tr}(P_{t+1}W)=16.0600$, within one standard error.

```python
# Finite-horizon LQR: the backward Riccati recursion, checked against direct optimisation and certainty equivalence.
import numpy as np
def t30_lqr_checks():
    r = np.random.default_rng(3006); n, m, H = 2, 1, 30
    A = np.array([[1.0, 0.1], [0.0, 1.0]]) + 0.05 * r.normal(size=(2, 2)); B = np.array([[0.0], [0.1]])
    Qc, Rc = np.eye(n), 0.1 * np.eye(m); x0 = np.array([1.0, -0.5])
    P = [None] * (H + 1); K = [None] * H; P[H] = Qc                    # terminal cost x' Q x
    for t in reversed(range(H)):
        G = Rc + B.T @ P[t + 1] @ B
        K[t] = -np.linalg.solve(G, B.T @ P[t + 1] @ A)
        P[t] = Qc + A.T @ P[t + 1] @ A + A.T @ P[t + 1] @ B @ K[t]
    # Direct minimisation: x_t is linear in (x0, u), so the total cost is a quadratic in u.
    Mx = np.zeros(((H + 1) * n, n)); Mu = np.zeros(((H + 1) * n, H * m)); Mx[:n] = np.eye(n)
    for t in range(H):
        Mx[(t + 1) * n:(t + 2) * n] = A @ Mx[t * n:(t + 1) * n]
        Mu[(t + 1) * n:(t + 2) * n] = A @ Mu[t * n:(t + 1) * n]; Mu[(t + 1) * n:(t + 2) * n, t * m:(t + 1) * m] = B
    Qbig = np.kron(np.eye(H + 1), Qc); Rbig = np.kron(np.eye(H), Rc)
    u = -np.linalg.solve(Mu.T @ Qbig @ Mu + Rbig, Mu.T @ Qbig @ Mx @ x0)
    xs = Mx @ x0 + Mu @ u; direct = xs @ Qbig @ xs + u @ Rbig @ u
    # With additive noise w ~ N(0, W) the same gains are optimal and the expected cost adds sum_t tr(P_{t+1} W).
    Wn = 0.01 * np.eye(n); rr = np.random.default_rng(3007); M = 20000
    X = np.tile(x0, (M, 1)); cost = np.zeros(M)
    for t in range(H):
        U = X @ K[t].T; cost += np.einsum('ij,jk,ik->i', X, Qc, X) + np.einsum('ij,jk,ik->i', U, Rc, U)
        X = X @ A.T + U @ B.T + rr.multivariate_normal(np.zeros(n), Wn, M)
    cost += np.einsum('ij,jk,ik->i', X, Qc, X)
    predicted = x0 @ P[0] @ x0 + sum(np.trace(P[t + 1] @ Wn) for t in range(H))
    return x0 @ P[0] @ x0, direct, cost.mean(), cost.std() / np.sqrt(M), predicted
t30_ric, t30_dir, t30_mc, t30_se, t30_pred = t30_lqr_checks()
print("Riccati cost-to-go %.6f vs direct quadratic minimisation %.6f" % (t30_ric, t30_dir))
print("with noise: Monte Carlo cost %.4f +- %.4f vs predicted x'P x + sum tr(P W) = %.4f" % (t30_mc, t30_se, t30_pred))
assert abs(t30_ric - t30_dir) < 1e-8 and abs(t30_mc - t30_pred) < 4 * t30_se
```

### Why model-based methods use short rollouts

The simulation lemma of Chapter 27 bounds the value error of a fixed policy evaluated in a model with one-step error $\varepsilon_m$ (in total variation, summed over next states) by $\gamma\varepsilon_mR_{\max}/(1-\gamma)^2$. Model-based policy optimization adds a second error: the policy being improved differs from the one that collected the data on which the model is accurate, by $\varepsilon_\pi$ in total variation. Janner et al. (2019) bound the gap between true and model returns by terms of the form $R_{\max}(\varepsilon_m+\varepsilon_\pi)/(1-\gamma)^2$ for full-length model rollouts, and show that branched rollouts of length $k$ from real states replace the horizon factor for the model error by one that grows with $k$, so short rollouts trade fewer synthetic samples for a smaller compounded model error; the precise constants are in the paper and are not reproduced here. *Value equivalence* (Grimm et al., 2020) asks a weaker question than accuracy: a model need only give the right Bellman updates for the policies and value functions that matter, which is what MuZero's training targets enforce and why a model can be useless as a simulator yet good for planning.

### Offline and model-based RL, 2023–2025

Recent empirical work has moved the question from "which conservative objective" to "where the bottleneck is". Park et al. (2024) found that the choice of policy-extraction method often matters more than the value-learning objective (behaviour-constrained policy gradients such as DDPG+BC outperformed advantage-weighted regression, which does not fully use the learned values) and that a major barrier is generalization of the policy to test-time states outside the data. Park et al. (2025) scaled offline datasets up to a thousand times the usual size, found that many offline algorithms saturate well below optimal performance, identified the horizon as the main cause, and showed that horizon-reduction techniques, including their method SHARSA, restore scaling. Flow Q-learning (Park, Li and Levine, 2025) uses an expressive flow-matching policy to model the data's action distribution but trains a one-step policy with RL, avoiding unstable backpropagation through the iterative flow sampler and iterative generation at test time. For using offline data online, Cal-QL (Nakamoto et al., 2023) makes CQL's values *calibrated* (a lower bound on the learned policy's value and an upper bound on a reference policy's), which addresses the poor fine-tuning behaviour of conservative initializations, and RLPD (Ball et al., 2023) showed that standard off-policy methods with a small set of design changes use offline data effectively, reporting a 2.5-fold improvement over earlier approaches. In model-based RL, DreamerV3 (Hafner et al., 2023) used one configuration across more than 150 tasks and collected diamonds in Minecraft from scratch, and TD-MPC2 (Hansen et al., 2024) planned in the latent space of a decoder-free model and trained a single 317-million-parameter agent on 80 tasks. All statements in this paragraph are from the papers' abstracts. Chapter 152 covers world-model objectives and flow-policy RL in more depth.

## Implementation laboratory

```python
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); rng = np.random.default_rng(0)

# Soft value as a smooth maximum: alpha * logsumexp(Q / alpha) -> max Q as alpha -> 0.
Q = torch.tensor([1.0, 0.8, -0.5])
for alpha in [1.0, 0.1, 0.01]:
    V = alpha * torch.logsumexp(Q / alpha, 0); pi = torch.softmax(Q / alpha, 0)
    print(f"alpha={alpha}: soft V {V.item():.4f}  policy {pi.numpy().round(3)}")

# Expectile regression approximates the max over in-distribution values as tau -> 1.
vals = torch.randn(1000) * 2 + 1
for tau in [0.5, 0.7, 0.9, 0.99]:
    v = torch.zeros(1, requires_grad=True); opt = torch.optim.Adam([v], 0.05)
    for _ in range(2000):
        u = vals - v; loss = (torch.abs(tau - (u < 0).float()) * u ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    print(f"expectile tau={tau}: {v.item():.3f}   (mean {vals.mean():.3f}, max {vals.max():.3f})")

# Offline extrapolation: within the data, reward increases with the action; outside, it collapses.
S = torch.zeros(2000, 1); A = torch.rand(2000, 1) * 0.6 - 0.3      # behaviour data cover actions in [-0.3, 0.3]
true_q = lambda a: a - 5 * torch.relu(a - 0.3) ** 2                  # beyond 0.3 the true value falls sharply
R = true_q(A)
qnet = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(qnet.parameters(), 1e-3)
for _ in range(3000):
    loss = F.mse_loss(qnet(torch.cat([S, A], 1)), R); opt.zero_grad(); loss.backward(); opt.step()
grid = torch.linspace(-3, 3, 601)[:, None]
with torch.no_grad(): qg = qnet(torch.cat([torch.zeros_like(grid), grid], 1)).squeeze()
best = grid[qg.argmax()]
inside = (grid.abs() <= 0.3).squeeze()
best_in = grid[inside][qg[inside].argmax()]
print(f"unconstrained argmax a={best.item():.2f}: predicted Q {qg.max():.2f}, true Q {true_q(best).item():.2f}")
print(f"argmax within the data support a={best_in.item():.2f}: true Q {true_q(best_in).item():.2f}")

# Compounding errors: once the learner leaves the expert's state distribution it cannot recover.
def compounding(p, T=100, trials=20000):
    first = rng.geometric(p, trials)                                # step of the first mistake
    return np.mean(np.clip(T - first + 1, 0, T))                    # every later step is a failure
for p in [0.005, 0.01, 0.02]:
    print(f"per-step error {p}: independent errors cost {p * 100:.1f}, compounding errors cost {compounding(p):.1f}")

# Cross-entropy method for model-predictive control on a double integrator.
def plan_cem(x, v, H=15, iters=5, pop=200, elite=20):
    mu, sd = np.zeros(H), np.ones(H)
    for _ in range(iters):
        U = np.clip(mu + sd * rng.standard_normal((pop, H)), -1, 1); costs = np.zeros(pop)
        xs, vs = np.full(pop, x), np.full(pop, v)
        for k in range(H):
            vs = vs + 0.1 * U[:, k]; xs = xs + 0.1 * vs; costs += xs ** 2 + 0.1 * vs ** 2 + 0.01 * U[:, k] ** 2
        el = U[np.argsort(costs)[:elite]]; mu, sd = el.mean(0), el.std(0) + 1e-3
    return mu[0]
x, v = 2.0, 0.0
for t in range(60):
    u = plan_cem(x, v); v += 0.1 * u; x += 0.1 * v
print(f"MPC with CEM drives the state from 2.0 to {x:.3f} (velocity {v:.3f})")
```

## Interview questions with model answers

**"What are TD3's three changes to DDPG and why?"** Clipped double Q (minimum of two target critics) counters overestimation; target policy smoothing averages the target over nearby actions so the actor cannot exploit sharp critic errors; delayed actor updates let the critic settle first.

**"Derive the optimal policy for the entropy-regularized objective."** Maximizing $`\mathbb{E}_\pi[Q-\alpha\log\pi]`$ equals minimizing $D_{\mathrm{KL}}(\pi\Vert\exp(Q/\alpha)/Z)$, so $\pi^\ast\propto\exp(Q/\alpha)$ and $V=\alpha\log\int\exp(Q/\alpha)$.

**"Why does SAC need the tanh correction and rsample?"** Squashing changes the density, so log-probabilities need $-\sum\log(1-\tanh^2u)$; the actor loss differentiates through sampled actions, which requires the reparameterized sample.

**"Why does standard off-policy RL fail offline?"** Bootstrapped targets and policy improvement query actions absent from the data, where Q-values are arbitrary extrapolations that the maximization exploits, and no new data can correct them.

**"Behavioural cloning has 98% validation accuracy but crashes in deployment. Why?"** Validation states come from the expert's distribution; in closed loop, small errors lead to unfamiliar states where errors grow, compounding quadratically over the horizon. Use DAgger, corrective augmentation, action chunking, or RL fine-tuning.

**"Why is MPC robust to model errors?"** It replans from the real observed state at every step and executes only the first action, so errors in long-horizon predictions are corrected before they accumulate.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. For robotics and autonomous-driving roles, these topics are the core of the RL interview: learning from fixed data, imitating experts without compounding errors, and using models without being exploited by their mistakes.

**Q1 (math). "Why does behavioural cloning's error grow quadratically with the horizon, and how does DAgger fix it?"** Suppose the learned policy makes a mistake with probability $\epsilon$ at each step in states drawn from the expert's distribution. Once it errs, it may reach states the expert never visited, where its error rate can be much higher, and in the worst case it never recovers. Ross and Bagnell (2010) showed that the expected total cost over a horizon $T$ can then be $O(\epsilon T^2)$: a mistake at step $t$ can cost up to $T-t$ further steps, and summing over $t$ gives the quadratic term. In the laboratory's worst-case simulation with $\epsilon=0.01$, the expected cost is $0.54$ for $T=10$ and $10.8$ for $T=50$, close to $\epsilon T^2/2$ while $\epsilon T$ is small, against $0.1$ and $0.5$ for an error rate that does not compound. DAgger (Ross, Gordon, and Bagnell, 2011) iteratively runs the current policy, asks the expert to label the states the policy actually visits, aggregates these labels into the training set, and retrains; this trains the policy on its own state distribution and gives cost $O(\epsilon T)$ under the no-regret conditions of online learning. The practical obstacle is that DAgger needs an interactive expert; alternatives include injecting noise into expert demonstrations so that they contain recovery behaviour (DART), and data augmentation with synthetic perturbations, which was used for driving policies as early as ALVINN and in NVIDIA's lane-following work.

**Q2 (depth). "A behavioural-cloning policy trained with mean squared error drives straight into an obstacle, although every demonstration swerves left or right around it. Why?"** The demonstrations are multimodal: in the same state, half the experts go left and half go right. Squared error is minimized by the conditional mean, which is straight ahead, an action no expert took. Any unimodal Gaussian policy has the same problem. Remedies are policies that represent multimodal distributions: mixture density networks, discretized actions with a categorical output, autoregressive action tokens, diffusion policies, which model the full conditional action distribution by denoising (Chi et al., 2023), and conditional VAEs with action chunking (ACT). Conditioning on a goal or a latent intention also helps, since it can make the distribution unimodal given the condition. The laboratory shows the mean-regression failure for a two-mode example, and the same issue explains why classification over discretized actions sometimes beats regression in robotics.

**Q3 (math). "How does implicit Q-learning avoid querying out-of-distribution actions, and what does expectile regression do?"** Offline RL fails because the Bellman target $\max_{a'}Q(s',a')$ evaluates actions not in the dataset, where the network's errors are unconstrained and the max selects overestimates. IQL never evaluates unseen actions. It fits a value function $V(s)$ by expectile regression on $Q(s,a)$ for dataset actions: the loss $\vert\tau-\mathbb{1}[u<0]\vert u^2$, with $u=Q(s,a)-V(s)$, weights positive residuals by $\tau$ and negative ones by $1-\tau$. For $\tau=0.5$ this gives the mean; as $\tau\to1$, the $\tau$-expectile approaches the maximum of $Q$ over the support of the dataset's actions in that state. Then $Q$ is trained with targets $r+\gamma V(s')$, and the policy is extracted by advantage-weighted regression on dataset actions, $\max\mathbb{E}[\exp(\beta(Q-V))\log\pi(a\mid s)]$. The result is an in-sample approximation of the max, a form of implicit conservatism, contrasting with CQL, which explicitly pushes down Q-values of policy actions and pushes up those of dataset actions.

**Q4 (stats). "You want to evaluate a new policy from logged data before deployment. Why is importance sampling dangerous for long horizons, and what is a doubly robust estimator?"** Trajectory-wise importance sampling weights each logged return by $\prod_{t=1}^T\pi(a_t\mid s_t)/\mu(a_t\mid s_t)$. If the per-step ratio has mean one and variance $v$, the product of $T$ independent such ratios has variance $(1+v)^T-1$, exponential in the horizon: with $v=0.1$ and $T=50$ it is about 116, so almost all trajectories get weights near zero and a few dominate. In the laboratory, the median weight at $T=50$ is $0.08$, and even 200,000 sampled trajectories estimate the variance as 73 instead of 116, because the weights are heavy-tailed and the rare huge ones are undersampled. Per-decision importance sampling, which weights each reward only by the ratios up to its time, helps but does not remove the exponential growth. A doubly robust estimator combines a learned model of the value, such as fitted Q evaluation, with importance-weighted corrections of the model's errors: it is unbiased if the propensities are correct and has low variance if the model is accurate (Jiang and Li, 2016). All these methods require overlap: if the new policy takes actions the logging policy never took, nothing in the data can tell you their value. For high-stakes deployment, off-policy estimates are therefore paired with conservative policy changes and online A/B tests (Chapter 31).

**Q5 (depth). "How does SAC tune its temperature automatically?"** SAC maximizes reward plus $\alpha$ times the policy entropy. Instead of fixing $\alpha$, Haarnoja et al. (2019) cast the problem as maximizing return subject to a minimum expected entropy $\bar{\mathcal H}$, and treat $\alpha$ as the Lagrange multiplier, updated by gradient descent on $\alpha(-\log\pi(a\mid s)-\bar{\mathcal H})$ averaged over sampled actions: if the policy's entropy is below the target, $\alpha$ increases, encouraging exploration, and if it is above, $\alpha$ decreases. The usual target for a $d$-dimensional continuous action space is $\bar{\mathcal H}=-d$. In practice $\log\alpha$ is optimized for positivity. This removes the most sensitive hyperparameter of the original SAC, whose best value depended strongly on the reward scale, and lets the exploration level adapt during training, high early and lower as the policy becomes competent.

**Q6 (depth). "Why do model-based methods such as MBPO use short model rollouts?"** A learned dynamics model has small one-step errors, but errors compound over multi-step rollouts, both because the predicted state drifts from reality and because the policy, optimized against the model, actively seeks regions where the model is wrong and optimistic ("model exploitation"). Janner et al. (2019) bounded the return discrepancy in terms of the model error and rollout length, which motivates branched rollouts: start short rollouts (often 1 to 5 steps) from real states in the replay buffer, add the imagined transitions to an off-policy learner such as SAC, and gradually lengthen them as the model improves. Ensembles of probabilistic models (PETS) capture both aleatoric uncertainty (each model predicts a Gaussian) and epistemic uncertainty (disagreement between models); sampling a model per rollout, or penalizing disagreement (as offline model-based methods MOPO and MOReL do), discourages the policy from exploiting regions where the models disagree.

**Q7 (depth). "Inverse RL: why is the reward not identifiable from demonstrations, and how do GAIL and maximum-entropy IRL handle it?"** Many rewards explain the same optimal behaviour: the zero reward makes every policy optimal, any potential-based shaping leaves optimal policies unchanged (Chapter 27, Q4), and positive scaling changes nothing. So IRL must choose among consistent rewards. Maximum-entropy IRL (Ziebart et al., 2008) assumes the expert chooses trajectories with probability proportional to $\exp(R(\tau))$, which resolves ambiguity by preferring the least committed explanation and gives a likelihood for the demonstrations; its gradient matches expected feature counts of the expert and the learner. GAIL (Ho and Ermon, 2016) skips recovering the reward: it trains a policy whose state–action occupancy measure matches the expert's, using a discriminator as in a GAN, which minimizes a Jensen–Shannon divergence between occupancies. GAIL produces a policy but not a transferable reward; adversarial IRL variants (AIRL) recover rewards that are disentangled from dynamics under some conditions.

**Q8 (depth). "Decision Transformer conditions on the desired return. When does that fail?"** Decision Transformer treats offline RL as sequence modelling: it is trained to predict actions given past states, actions, and returns-to-go, and at test time is prompted with a high target return. It works when the dataset contains trajectories reaching high returns and when returns are a reliable function of actions. It fails in stochastic environments: a trajectory may have reached a high return through luck, so conditioning on high return selects actions that were followed by lucky outcomes, not actions that cause high expected return (Paster et al., 2022). It also cannot stitch together sub-trajectories into a better trajectory than any in the dataset, which dynamic-programming methods such as IQL can, since it does not use Bellman backups. Return-conditioned imitation is therefore best seen as filtered behavioural cloning, strongest when the data contain good behaviour, and weaker than value-based offline RL when improvement beyond the data is needed.

**Q9 (breadth). "How do you transfer a policy from simulation to a real robot?"** The gap comes from inaccurate dynamics (friction, motor delays, contact), sensing differences (rendering, noise, calibration), and unmodelled effects. Domain randomization trains on a wide distribution of simulator parameters, such as masses, friction, latency, lighting, and textures, so that the real world looks like one more sample (Tobin et al., 2017; OpenAI's Rubik's-cube hand used automatic curricula over randomization ranges). System identification measures or learns real parameters to make the simulator match; adaptive policies infer parameters online from history, as in rapid motor adaptation for legged robots. Real data are used for fine-tuning or for learning residual corrections, and safety constraints and conservative controllers limit risk during transfer. The diagnostic is to compare state trajectories in simulation and reality under the same commands, which localizes the gap before blaming the policy.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: compounding errors. A policy errs with prob eps per step; after an error it stays off-distribution
# and errs every step (worst case). Expected cost ~ eps T^2 / 2 for small eps T.
eps = 0.01
for T in (10, 50, 100):
    errs = rng.random((20000, T)) < eps; first = np.where(errs.any(1), errs.argmax(1), T)
    cost = T - first
    print(f"Q1 T={T}: mean cost {cost.mean():.2f}, eps T^2/2 = {eps * T * T / 2:.2f}, eps T = {eps * T:.2f}")

# Q2: MSE regression on a two-mode demonstration predicts the mean action.
s = rng.standard_normal((2000, 1)); acts = np.where(rng.random(2000) < 0.5, -1.0, 1.0)
net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1)); opt = torch.optim.Adam(net.parameters(), 1e-2)
S_, A_ = torch.tensor(s, dtype=torch.float32), torch.tensor(acts, dtype=torch.float32)[:, None]
for _ in range(500): opt.zero_grad(); ((net(S_) - A_) ** 2).mean().backward(); opt.step()
print("Q2 MSE policy mean |action|:", round(net(S_).abs().mean().item(), 3), " (expert actions are +-1)")

# Q3: expectiles approach the maximum of the support as tau -> 1.
q = rng.uniform(0, 1, 20000)
def expectile(x, tau):
    v = x.mean()
    for _ in range(200):
        w = np.where(x > v, tau, 1 - tau); v = np.sum(w * x) / np.sum(w)
    return v
print("Q3 expectiles of U(0,1) for tau = 0.5, 0.9, 0.99, 0.999:", [round(expectile(q, t), 4) for t in (0.5, 0.9, 0.99, 0.999)])

# Q4: variance of a product of T per-step ratios with mean 1 and variance v = 0.1.
v = 0.1
for T in (10, 50):
    ratios = rng.gamma(shape=1 / v, scale=v, size=(200_000, T)); prod = ratios.prod(1)
    print(f"Q4 T={T}: empirical variance {prod.var():.2f}, theory (1+v)^T - 1 = {(1 + v) ** T - 1:.2f}; median weight {np.median(prod):.3f}")

# Q5: the temperature update raises alpha when entropy is below the target.
for ent in (-3.0, 0.0):
    log_alpha = torch.zeros(1, requires_grad=True); target = -1.0
    loss = -(log_alpha.exp() * (torch.tensor(-ent) + target)).mean()   # J(alpha) = E[-alpha (log pi + H_target)], with E[-log pi] = ent
    loss.backward(); print(f"Q5 policy entropy {ent}: d loss / d log alpha = {log_alpha.grad.item():+.2f} (negative -> alpha increases)")
```

**Q10 (math). "Prove that generalized policy improvement never does worse than the policies it combines."** Let $\bar Q(s,a)=\max_iQ^{\pi_i}(s,a)$ for one reward, and let $\pi$ be greedy with respect to $\bar Q$. For each $i$, $`Q^{\pi_i}(s,a)=r(s,a)+\gamma\thinspace\mathbb{E}_{s'}[Q^{\pi_i}(s',\pi_i(s'))]\le r(s,a)+\gamma\thinspace\mathbb{E}_{s'}[\max_{a'}\bar Q(s',a')]`$, and the right side is $(T^\pi\bar Q)(s,a)$ because $\pi$ picks the maximizing action. Taking the maximum over $i$ gives $\bar Q\le T^\pi\bar Q$. $T^\pi$ is monotone and a contraction with fixed point $Q^\pi$, so iterating gives $\bar Q\le Q^\pi$. With successor features, $`Q^{\pi_i}_w=\psi^{\pi_i\top}w`$ is available for any new $w$ without learning, which is what makes the result useful for transfer.

**Q11 (depth). "Why is hindsight relabelling valid for off-policy learning, and when is it biased?"** A transition $(s,a,s')$ is a sample of the environment's dynamics, which do not depend on the goal; the goal enters only the reward $r(s',g)$, a known function. Storing the transition with any goal and the recomputed reward is therefore a correct sample for learning $Q(s,a,g)$ with an off-policy method. The bias arises from how the goal is chosen: picking as goal a state that the transition actually led to conditions on the outcome, so in stochastic environments the relabelled data overstate how reliably $a$ leads to $g$. In deterministic environments the relabelled data are exact.

**Q12 (design). "Your hierarchical agent's learned options all terminate after one step. Diagnose and fix."** With termination learned by gradient and no cost for switching, terminating every step is never worse in the training objective, because the high-level policy can then pick the best primitive at every step; the hierarchy collapses into a flat policy. Add a deliberation cost (a small penalty per option switch) or a termination regularizer, fix minimum option durations, or define options through subgoals (a high-level policy that sets goals every $c$ steps), and check that the options are reused across tasks, which is the reason to have them.

```python
# Checks for Q10-Q12.
import numpy as np
rng = np.random.default_rng(7)
# Q10: Bellman operator of the greedy policy applied to max_i Q_i dominates max_i Q_i (one random MDP, two policies).
nS, nA, g = 5, 2, 0.9
T = rng.dirichlet(np.ones(nS), size=(nS, nA)); r = rng.normal(size=(nS, nA))
def Q_of(pi):
    Ppi = T[np.arange(nS), pi]; V = np.linalg.solve(np.eye(nS) - g * Ppi, r[np.arange(nS), pi]); return r + g * T @ V
Qs = [Q_of(rng.integers(nA, size=nS)) for _ in range(2)]; Qbar = np.maximum(*Qs)
TQ = r + g * T @ Qbar.max(1); print("Q10 min of T^pi Qbar - Qbar:", (TQ - Qbar).min().round(4))
assert (TQ - Qbar).min() >= -1e-12 and np.all(Q_of(Qbar.argmax(1)) >= Qbar - 1e-9)
# Q11: with a noisy transition, relabelled data overstate reliability.
p_success = 0.3                       # action reaches the intended neighbour with probability 0.3, else stays
outcomes = rng.random(10000) < p_success
print("Q11 true success rate", p_success, "; success rate in data relabelled with the reached state as goal:", 1.0)
# Q12: switching cost makes a long option preferable when its value is close to that of the best primitive.
v_long, v_prim_per_step, steps, cost = 0.95 * 10, 1.0, 10, 0.1
print("Q12 value of 10 primitives with switching cost:", v_prim_per_step * steps - cost * steps, "vs one 10-step option:", v_long - cost)
```

**Q13 (math). "Why is pessimism the right principle offline, when optimism is right online?"** Online, an optimistic error is corrected by trying the action; offline, it never is. In a logged bandit with confidence widths $b_a$, the lower-confidence-bound choice satisfies $\mu_{a^\ast}-\mu_{\hat a}\le2b_{a^\ast}$ whenever the intervals hold: its loss depends only on how well the data cover the optimal action (single-policy concentrability), not on all actions. The greedy choice can pick a rarely logged arm with a lucky mean, and the optimistic choice prefers exactly those arms. In MDPs, pessimistic value iteration subtracts the bonus that online exploration adds and gets a bound in terms of the uncertainty along the optimal policy's trajectories. Two caveats belong in the answer: pessimism cannot create information (with poor coverage of good actions it settles for the behaviour policy's quality), and lower bounds show that offline evaluation can need exponentially many samples in the horizon even with linear realizability and good feature coverage.

**Q14 (math). "What exactly does CQL's regularizer do to the values?"** In the tabular case the CQL update is $Q\leftarrow T^\pi Q-\alpha(\pi/\pi_\beta-1)$, so the learned values satisfy $\hat V=V^\pi-\alpha(I-\gamma P_\pi)^{-1}\chi^2(\pi\Vert\pi_\beta)$: an underestimate that is zero on the behaviour policy and grows with the chi-squared divergence from it, compounded over the horizon. Policy improvement on $\hat Q$ therefore maximizes return minus a divergence penalty, which is a behaviour-regularized objective written in value space. It is not a pointwise lower bound on $Q$: for actions the target takes less often than the behaviour policy the local term raises $\hat Q$. Large $\alpha$ collapses to behaviour cloning; small $\alpha$ restores extrapolation error.

**Q15 (math). "Prove that behaviour cloning's extra cost is at most $\varepsilon H^2$, and say whether that is the whole story."** Couple learner and expert until the first disagreement; before it the learner sees the expert's state distribution, so the probability of a disagreement by step $t$ is at most $t\varepsilon$, and afterwards the cost is at most 1 per step; summing, $\sum_tt\varepsilon\le\varepsilon H^2$. The bound is tight for unrecoverable errors. DAgger reduces it to order $uH\varepsilon$ with interactive labels and a recoverability constant $u$. It is not the whole story: Rajaraman et al. show $\vert S\vert H^2/N$ is a lower bound in tabular problems even with expert queries, while Foster, Block and Misra (2024) show that log-loss behaviour cloning with a well-specified policy class can be horizon-independent when cumulative payoffs are bounded, and linear in $H$ for dense rewards. The quadratic term is a property of the 0-1 imitation loss in the worst case, not of cloning per se.

**Q16 (math). "Derive the LQR controller and explain certainty equivalence."** Suppose $V_{t+1}(x)=x^\top P_{t+1}x+c_{t+1}$. Minimizing $x^\top Qx+u^\top Ru+\mathbb E[V_{t+1}(Ax+Bu+w)]$ over $u$, the noise contributes only $\mathrm{tr}(P_{t+1}W)$, and the quadratic in $u$ gives $u=-(R+B^\top P_{t+1}B)^{-1}B^\top P_{t+1}Ax$ and the Riccati update $P_t=Q+A^\top P_{t+1}A-A^\top P_{t+1}B(R+B^\top P_{t+1}B)^{-1}B^\top P_{t+1}A$. The gain does not depend on $W$: the optimal stochastic controller equals the deterministic one (certainty equivalence), a property of linear dynamics, quadratic cost and additive noise that fails with multiplicative noise, constraints, or partial observation without separation. In the laboratory the Riccati cost equals direct optimization to six decimals and a noisy Monte Carlo cost agrees with $x_0^\top P_0x_0+\sum\mathrm{tr}(P_{t+1}W)$ within one standard error.

## Exercises

**Exercise 30.1.** Show that the soft value $V=\alpha\log\sum_a\exp(Q(s,a)/\alpha)$ lies between $\max_aQ$ and $\max_aQ+\alpha\log|\mathcal{A}|$.

*Solution.* The sum is at least the largest term and at most $|\mathcal{A}|$ times it; take $\alpha\log$.

**Exercise 30.2.** With action dimension 6, what target entropy does SAC's default use, and what does $\alpha$ do if the policy's entropy is $-10$?

*Solution.* $-6$. Entropy below target makes $\log\pi+\bar{\mathcal{H}}>0$ on average, and minimizing $-\alpha(\log\pi+\bar{\mathcal{H}})$ increases $\alpha$, raising the entropy bonus.

**Exercise 30.3.** Why does the IQL value function with $\tau\to1$ approach the maximum over dataset actions, not over all actions?

*Solution.* The expectile is computed only from $Q(s,a)$ at dataset actions $a$; as $\tau\to1$ it approaches their supremum, never evaluating actions outside the data.

**Exercise 30.4.** A learner errs with probability 1% per step on the expert's distribution and, once off-distribution, fails for the rest of a 100-step episode. Estimate the expected number of failed steps, compared with independent errors.

*Solution.* Independent errors: about 1. Compounding: the first error occurs at step $k$ with probability about $0.01\cdot0.99^{k-1}$ and costs $100-k$; the expectation is about $\sum_k0.01\cdot0.99^{k-1}(100-k)\approx36$.

**Exercise 30.5.** Compute the successor representation of a two-state chain that alternates deterministically between the states, with $\gamma=0.5$, and the values for the reward $r=(1,0)$.

*Solution.* $`P=\begin{pmatrix}0&1\cr 1&0\end{pmatrix}`$, so $`M=(I-0.5P)^{-1}=\frac{1}{0.75}\begin{pmatrix}1&0.5\cr 0.5&1\end{pmatrix}=\begin{pmatrix}4/3&2/3\cr 2/3&4/3\end{pmatrix}`$. $V=Mr=(4/3,2/3)$: from state 1 the agent collects $1+0.25+0.0625+\cdots=4/3$.

**Exercise 30.6.** An option moves 10 cells deterministically in a corridor and has reward $\gamma^9$ if it reaches the goal at its last step and 0 otherwise. Write its model $R(s,o)$ and $P(s'\mid s,o)$ for a start state 10 cells from the goal and for one 20 cells away.

*Solution.* From 10 cells away: $R=\gamma^9$, and the option ends at the goal (terminal), so $P$ is zero on non-terminal states. From 20 cells away: $R=0$ and $P(s+10\mid s,o)=\gamma^{10}$, the discount being folded into the model.

**Exercise 30.7.** In the bit-flipping task with $n$ bits, what is the probability that a uniformly random policy reaches a random goal within $n$ steps? Use it to explain why the agent without relabelling learns almost nothing at $n=40$.

*Solution.* Averaged over a uniformly random goal, the walk's position at any step equals the goal with probability $2^{-n}$, so by the union bound the probability of reaching the goal within $n$ steps is at most $n2^{-n}$, about $3.6\times10^{-11}$ at $n=40$. With essentially no successes, every reward is $-1$ and the value function contains no information about where the goal is; relabelling turns every episode into successes for the goals actually reached.

**Exercise 30.8.** Show that in the tabular CQL evaluation update, $\mathbb E_{a\sim\pi}\big[\pi(a\mid s)/\pi_\beta(a\mid s)-1\big]=\chi^2(\pi\Vert\pi_\beta)(s)\ge0$.

*Solution.* $\sum_a\pi(\pi/\pi_\beta-1)=\sum_a\pi^2/\pi_\beta-1=\sum_a(\pi-\pi_\beta)^2/\pi_\beta$, using $\sum_a\pi=\sum_a\pi_\beta=1$; the last form is the chi-squared divergence and is nonnegative.

**Exercise 30.9.** In a logged two-armed bandit, arm 1 (mean 0.6) has 400 pulls and arm 2 (mean 0.5) has 4 pulls. With $\delta=0.1$, what loss does LCB guarantee, and why is the greedy rule risky here?

*Solution.* $b_1=\sqrt{\log(40)/800}\approx0.068$, so LCB loses at most $2b_1\approx0.136$ with probability 0.9, and in fact it picks arm 2 only if $\hat\mu_2-b_2>\hat\mu_1-b_1$, where $b_2\approx0.68$, which is impossible for rewards in $[0,1]$ unless $\hat\mu_1$ is very low. The greedy rule picks arm 2 whenever its four pulls average more than $\hat\mu_1$, which happens with substantial probability (for example, three or four successes).

**Exercise 30.10.** Show that the gradient of the maximum-entropy IRL log-likelihood is the difference of feature expectations and that the log-likelihood is concave.

*Solution.* $\ell(w)=w^\top\bar f-\log\sum_\tau e^{w^\top f(\tau)}$; differentiating the log-sum-exp gives $\mathbb E_{p_w}[f]$. Its Hessian is $`\mathrm{Cov}_{p_w}(f)\succeq0`$, so $-\log Z$ is concave and $\ell$ is concave.

**Exercise 30.11.** For scalar LQR with $A=1$, $B=1$, $Q=1$, $R=1$ and infinite horizon, find the stationary $P$ and gain $K$.

*Solution.* The algebraic Riccati equation $P=1+P-P^2/(1+P)$ gives $P^2=1+P$, so $P=(1+\sqrt5)/2\approx1.618$, and $K=-P/(1+P)\approx-0.618$.

## Fundamentals and follow-up

### Logged policy support

**Fundamentals.** A logged policy always takes action A in a context. Can its logs by themselves measure the reward for action B in that same context?

**Follow-up.** At a fixed context a behavior policy selects A with probability $1/4$. The target always selects A. A log has rewards 3 and 1 from A and two rewards from B. Compute the ordinary importance-sampling estimate.

### Worked solutions

**Fundamentals.** They contain no B outcomes for the context. Measuring B would require additional evidence, such as a study with B assignments or a justified structural assumption that links it to observed actions.

**Follow-up.** Each logged A reward is weighted by $1/(1/4)=4$ and the B rewards are weighted by zero. Divide the weighted sum by all four observations, obtaining $(12+4)/4=4$. The estimate can exceed the sample's maximum reward because the observed weights average to 2 in this finite sample.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) covers SAC, offline RL, imitation, and model-based methods; *Algorithms for Decision Making* ([B07](source:B07)) treats planning, MPC, and imitation; the MIT 6.231 slides ([B18](source:B18)) cover dynamic programming foundations including LQR. Primary sources: Silver et al., "Deterministic policy gradient algorithms" (2014); Lillicrap et al., "DDPG" (2016); Fujimoto, van Hoof, and Meger, "TD3" (2018); Haarnoja et al., "Soft actor-critic" (2018, and "algorithms and applications", 2019); Fujimoto, Meger, and Precup, "BCQ" (2019); Kumar et al., "CQL" (2020); Kostrikov, Nair, and Levine, "IQL" (2022); Fujimoto and Gu, "TD3+BC" (2021); Levine et al., "Offline reinforcement learning: tutorial, review, and perspectives" (2020); Chen et al., "Decision Transformer" (2021); Ross and Bagnell (2010); Ross, Gordon, and Bagnell, "DAgger" (2011); Abbeel and Ng (2004); Ziebart et al. (2008); Ho and Ermon, "GAIL" (2016); Sutton, "Dyna" (1991); Janner et al., "MBPO" (2019); Chua et al., "PETS" (2018); Hafner et al., "Dreamer" (2020, 2023); Schrittwieser et al., "MuZero" (2020); Silver et al., "AlphaZero" (2018). Temporal abstraction, goals and successor features: Sutton, Precup, and Singh, "Between MDPs and semi-MDPs" (AIJ 1999); Bacon, Harb, and Precup, "The option-critic architecture" (AAAI 2017); Nachum et al., "Data-efficient hierarchical reinforcement learning" (HIRO, NeurIPS 2018); Machado, Bellemare, and Bowling, "A Laplacian framework for option discovery" (ICML 2017); Schaul et al., "Universal value function approximators" (ICML 2015); Andrychowicz et al., "Hindsight experience replay" (NeurIPS 2017); Dayan, "Improving generalization for temporal difference learning: the successor representation" (1993); Barreto et al., "Successor features for transfer in reinforcement learning" (NeurIPS 2017); Touati and Ollivier, "Learning one representation to optimize all rewards" (NeurIPS 2021); Stachenfeld, Botvinick, and Gershman, "The hippocampus as a predictive map" (Nature Neuroscience 2017). Theory sections: Silver et al. (2014) for the deterministic policy gradient; Haarnoja et al. (2018) for soft policy iteration; Jin, Yang and Wang, "Is pessimism provably efficient for offline RL?" (2021); Rashidinejad, Zhu, Ma and Jiao, "Bridging offline reinforcement learning and imitation learning: a tale of pessimism" (2021); Xie et al., "Bellman-consistent pessimism" (2021); Wang, Foster and Kakade, "What are the statistical limits of offline RL with linear function approximation?" (2020); Kumar et al. (2020) for CQL's analysis; Ross and Bagnell (2010); Ross, Gordon and Bagnell (2011); Rajaraman et al., "Toward the fundamental limits of imitation learning" (2020); Foster, Block and Misra, "Is behavior cloning all you need? Understanding horizon in imitation learning" (2024); Ziebart et al. (2008, 2010); Abbeel and Ng (2004); Ho and Ermon (2016); Cao, Cohen and Szpruch (2021) and Skalse et al. (2023) on reward identifiability; Dean et al. (2020) and Simchowitz and Foster (2020) on learning LQR; Janner et al. (2019); Grimm et al., "The value equivalence principle" (2020); Park et al. (2024, 2025); Park, Li and Levine, "Flow Q-learning" (2025); Nakamoto et al., "Cal-QL" (2023); Ball et al., "RLPD" (2023); Hafner et al., "DreamerV3" (2023); Hansen, Su and Wang, "TD-MPC2" (2024).
