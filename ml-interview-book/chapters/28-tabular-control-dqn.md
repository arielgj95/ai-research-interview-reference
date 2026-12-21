# Tabular control and deep Q-learning

Suppose an agent moves through a small grid. It does not know which moves lead to a reward, so it tries actions and records what happens. It can keep a table with one entry per state and action, then improve its decisions as those estimates improve. The question is what number it should use to update the table after each move. SARSA uses the value of the next action the agent actually takes. Q-learning uses its current estimate of the best next action. That choice matters whenever the agent explores.

## Tabular control

### SARSA

Let $Q(s,a)$ be the current estimate of the discounted return for first taking action $a$ in state $s$. After taking it, observe a reward $r$ and the next state $s'$. If $s'$ is nonterminal, sample the next action $a'$ from the behavior policy $\pi(\cdot\mid s')$. Estimate the current return by the observed reward plus the estimated continuation, $y=r+\gamma Q(s',a')$, where $\gamma$ discounts future rewards. The return ends after the terminal transition, so use $y=r$ if $s'$ is terminal.

One update moves the old estimate a fraction $\alpha$ of the way toward $y$. Expanding $(1-\alpha)Q(s,a)+\alpha y$ gives

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma Q(s',a')-Q(s,a)\big].
```

The name SARSA lists the state, action, reward, next state, and next action used by the update. The next action is sampled from the policy that collects the data, so its target accounts for exploration. Expected SARSA replaces $Q(s',a')$ with $\sum_{a'}\pi(a'\mid s')Q(s',a')$. This has the same conditional mean for the observed $s'$ and removes the extra randomness from picking $a'$. It does not remove randomness in the reward or successor state.

### Q-learning

Q-learning (Watkins, 1989) bootstraps from the greedy action at the next state regardless of which action the behaviour policy will take:

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big].
```

To see which quantity this estimates, let $P(s'\mid s,a)$ be the transition probabilities and let $R(s,a)$ be the mean immediate reward. For a fixed table $Q$, averaging the sampled target over $r,s'$ gives

```math
\mathbb E\left[r+\gamma\max_{a'}Q(s',a')\mid s,a\right]
=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a').
```

Treat the maximum at a terminal state as zero. An optimal action-value table satisfies this equation with $Q(s,a)$ on the left because the agent can choose the best first action after it reaches $s'$. Q-learning uses the sampled target to move toward that equation. The policy deciding which training experiences to collect can still explore. We call this off-policy because the target evaluates a greedy choice at $s'$, while the behavior policy can take a different action there. There is no importance ratio for that next action because the update enumerates its possible values and does not sample the action used in the target.

In a finite tabular MDP with bounded rewards and $0\le\gamma<1$, the standard convergence guarantee requires that every state-action pair be visited infinitely often. Along the visits to each pair, the nonnegative step sizes must sum to infinity and their squares must have a finite sum. For example, on the $n$-th visit, $\alpha_n=1/n$ has both properties. The first condition keeps the accumulated correction large enough to remove the effect of initialization. The second keeps the accumulated variance from sample noise finite. The visited pairs and step sizes matter even though the behavior policy need not be greedy.

**Quick exercise.** The current estimate is $Q(s,a)=4$. The reward is $1$, the successor is nonterminal, $\gamma=0.9$, and $\alpha=0.5$. At the next state the two action estimates are $2$ and $6$, with the behavior policy choosing the action valued at $2$. What are the updated estimates?

**Solution.** SARSA uses target $1+0.9\cdot2=2.8$ and updates to $4+0.5(2.8-4)=3.4$. Q-learning uses target $1+0.9\cdot6=6.4$ and updates to $4+0.5(6.4-4)=5.2$. If the successor is terminal, both targets are $1$ and both updates give $2.5$.

**Cliff walking** (Sutton and Barto) shows the difference. An agent must walk along a cliff edge to a goal; falling costs $-100$. With $\epsilon$-greedy exploration, Q-learning learns the optimal path right along the edge, because its target assumes greedy future behaviour, but while exploring it occasionally falls. SARSA learns a safer path farther from the edge, because its values account for the exploratory actions it will actually take. SARSA achieves higher reward during learning; Q-learning learns the policy that is optimal once exploration stops.

### Exploration

An agent that always acts greedily on its current estimates may never discover better actions. $\epsilon$-greedy chooses a random action with probability $\epsilon$ and the greedy action otherwise (some conventions draw the random action from all actions, including the greedy one). Decaying $\epsilon_t\to0$ appropriately gives GLIE (greedy in the limit with infinite exploration), which together with SARSA guarantees convergence to optimal behaviour. Boltzmann (softmax) exploration chooses $a$ with probability proportional to $\exp(Q(s,a)/\tau)$, preferring better actions among the non-greedy ones, but it is sensitive to the scale of $Q$ and can explore too little when value differences are large. Optimistic initialization (initializing $Q$ above any achievable value) makes the agent try every action until experience pulls estimates down; it is effective early but stops exploring once estimates are accurate and does not handle nonstationarity. Count-based bonuses, adding $\beta/\sqrt{N(s,a)}$ to rewards or values, and upper-confidence-bound action selection direct exploration toward uncertain actions (Chapter 31).

Exploration is about gathering information, not about randomness. Random dithering explores efficiently only when good behaviour is a few random steps away. In sparse-reward problems, where reward arrives only after a long specific sequence of actions, the probability that $\epsilon$-greedy stumbles upon it can be exponentially small in the sequence length, and exploration becomes the bottleneck. Directed exploration (count- or curiosity-based bonuses, Go-Explore's return to promising states) or demonstrations are needed. Once a reward is discovered, it propagates backward one step per update with one-step methods; $n$-step returns and eligibility traces propagate it faster.

### Overestimation and double Q-learning

The max in Q-learning's target is a biased estimator of the maximum of expected values. If $\hat Q(s',a)=Q(s',a)+\varepsilon_a$ with zero-mean noise, then by Jensen's inequality (max is convex),

```math
\mathbb{E}\big[\max_a\hat Q(s',a)\big]\ge\max_a\mathbb{E}\big[\hat Q(s',a)\big]=\max_aQ(s',a).
```

With many actions of equal true value, the expected maximum of the noisy estimates grows with the noise level and the number of actions: for $K$ actions with independent centered Gaussian errors with standard deviation $\sigma$, the bias is about $\sigma\sqrt{2\ln K}$ for large $K$. While the estimates remain noisy, bootstrapping can propagate upward max bias to predecessor states. The policy may then favor actions that look good partly because their estimates are noisy.

Double Q-learning (van Hasselt, 2010) decouples selection from evaluation with two estimators: one chooses the maximizing action, the other evaluates it,

```math
Q_A(s,a)\leftarrow Q_A(s,a)+\alpha\big[r+\gamma Q_B\big(s',\arg\max_{a'}Q_A(s',a')\big)-Q_A(s,a)\big],
```

with the roles swapped at random on each update. If the two estimators' errors are independent, the evaluation is unbiased for the chosen action, and the overall estimate tends to be underestimated rather than overestimated. It does not remove all bias, since the chosen action is still selected with noise, but it removes the systematic upward drift.

### Off-policy learning with importance sampling

To evaluate a target policy $\pi$ from episodes generated by a behaviour policy $\mu$, weight each return by the likelihood ratio of the trajectory,

```math
\rho_{t:T-1}=\prod_{k=t}^{T-1}\frac{\pi(a_k\mid s_k)}{\mu(a_k\mid s_k)},
```

because the transition probabilities cancel in the ratio of trajectory probabilities, leaving only the policies. Ordinary importance sampling averages $\rho G$ and is unbiased when $\mu$ covers $\pi$ (i.e. $\mu(a\mid s)>0$ wherever $\pi(a\mid s)>0$); its variance can be enormous because a product of many ratios can be huge. Weighted importance sampling divides by the sum of the weights, trading a small bias for much lower variance. Per-decision importance sampling weights each reward only by the ratios of actions up to that reward, since later actions cannot affect it. Coverage concerns states as well as actions: if $\mu$ never reaches a region that $\pi$ visits, no reweighting can recover it. These issues recur throughout off-policy and offline RL (Chapter 30) and in PPO's ratio clipping (Chapter 29).

## Deep Q-networks

### From tables to networks

A table cannot represent $Q$ for large or continuous state spaces. A neural network $Q_\theta(s,a)$ generalizes across similar states. For discrete actions, the network takes $s$ and outputs a vector of $|\mathcal{A}|$ values in one pass, so the max in the target and the greedy action cost one forward pass. Naively applying the Q-learning update with a network, $\theta\leftarrow\theta+\alpha[r+\gamma\max_{a'}Q_\theta(s',a')-Q_\theta(s,a)]\nabla_\theta Q_\theta(s,a)$, is unstable for three compounding reasons: consecutive samples are highly correlated, violating the independence that SGD assumes; the target moves with every update because it uses the same parameters being trained, so the network chases its own predictions; and an update to $\theta$ for one state changes values of all similar states, including those used in the target.

### DQN: target networks and replay

DQN (Mnih et al., 2015) learned to play Atari games from pixels with two stabilizers.

**Target network.** Targets are computed with a separate copy $\theta^-$ of the parameters, updated only periodically (hard updates every $C$ steps, e.g. 10,000) or slowly ($\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$, Polyak averaging with small $\tau$):

```math
y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a'),\qquad\mathcal{L}(\theta)=\mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\big[\ell\big(y-Q_\theta(s,a)\big)\big].
```

Freezing the target turns each period into a supervised regression toward fixed targets, approximately one application of the Bellman operator per period, which is fitted Q iteration. A stop-gradient on the target alone (using current parameters, detached) is not enough: the target still shifts after every gradient step. The target network's parameters receive no optimizer updates and no gradients; they are copied.

**Experience replay.** Transitions are stored in a large buffer (one million in DQN) and minibatches are sampled uniformly from it. Replay breaks temporal correlations, reuses each experience many times (data efficiency), and smooths the training distribution over many past policies. It makes DQN off-policy, since the buffer contains actions chosen by older policies, which Q-learning's target accommodates. The buffer is itself a distribution that lags the current policy: a buffer that is too small forgets rare experiences and makes the data distribution track the current policy too closely; one that is too large trains on stale behaviour.

**Loss.** DQN used the Huber loss (quadratic for small errors, linear beyond a threshold), equivalent to clipping the TD-error gradient to $[-1,1]$. Large TD errors, common early in training or after rare rewards, would otherwise produce huge gradients that destabilize the network. DQN also clipped rewards to $[-1,1]$ across games, which made one set of hyperparameters work across games of different reward scales at the cost of erasing differences between small and large rewards.

**Architecture and inputs.** Atari DQN stacked the last four frames to make the state approximately Markov (velocity becomes visible), passed them through three convolutional layers and a dense layer, and output 18 action values. Recurrent alternatives (DRQN, R2D2) carry a hidden state instead of stacking frames, which handles longer-range partial observability.

**Update ratio.** The ratio of gradient steps to environment steps (replay ratio, or UTD ratio) trades data efficiency against stability: many updates per new transition extract more from the data but overfit early experience and amplify bootstrapping errors, causing loss of plasticity and divergence; resetting parts of the network periodically and ensembles of critics allow higher ratios.

### The deadly triad

Function approximation, bootstrapping, and off-policy training together can make value estimates diverge, even in simple linear settings (Baird's counterexample; Sutton and Barto, chapter 11). Each pair is manageable: on-policy TD with linear approximation converges; off-policy Monte Carlo (no bootstrapping) with function approximation is regression and converges; off-policy tabular Q-learning converges. Bootstrapping feeds estimation errors back into targets. Function approximation spreads each update to other states, so a correction at one state can increase errors at states used in its own targets. Off-policy data means the states whose values are updated need not be those the target policy visits, so errors in rarely updated states used in targets are never corrected. DQN's target network and replay mitigate the feedback but do not remove it; overestimation from the max adds an upward pressure. Diverging Q-values, values far above any achievable return, are the characteristic symptom.

## Rainbow: the extensions

Rainbow (Hessel et al., 2018) combined six extensions to DQN, each addressing a different weakness, and found their benefits largely additive.

**Double DQN** (van Hasselt, Guez, and Silver, 2016) applies double Q-learning with the two networks already available: the online network selects, the target network evaluates,

```math
y=r+\gamma(1-d)\thinspace Q_{\theta^-}\big(s',\arg\max_{a'}Q_\theta(s',a')\big).
```

Using the online network for selection uses the freshest estimate of which action is best, while the target network provides a less correlated evaluation. It reduces overestimation substantially at no extra cost.

**Dueling networks** (Wang et al., 2016) split the head into a state-value stream $V(s)$ and an advantage stream $A(s,a)$, combined as

```math
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal{A}|}\sum_{a'}A(s,a').
```

Subtracting the mean advantage makes the decomposition identifiable: without it, any constant could be moved between $V$ and $A$. The benefit is that $V(s)$ is learned from every update in a state, whatever action was taken, which helps in states where the action matters little; it is an architectural change, orthogonal to Double DQN's change to the target, and helps less when actions always matter.

**Prioritized experience replay** (Schaul et al., 2016) samples transitions with probability proportional to $p_i^\alpha$, where $p_i=|\delta_i|+\epsilon$ is the latest absolute TD error, so surprising transitions are replayed more. Non-uniform sampling biases the expected update, which is corrected by importance weights $w_i=(N\cdot P(i))^{-\beta}$, normalized by their maximum, with $\beta$ annealed toward 1 by the end of training. Priorities are updated only when a transition is sampled, so most are stale; sum-tree data structures make sampling and updating $O(\log N)$. PER can hurt when TD errors are dominated by noise (stochastic rewards make noisy transitions look perpetually surprising) and when it oversamples a few transitions, overfitting them.

**Multi-step returns** use $n$-step targets, $y=\sum_{k=0}^{n-1}\gamma^kr_{t+k+1}+\gamma^n\max_{a'}Q_{\theta^-}(s_{t+n},a')$, propagating rewards $n$ times faster. With replay they are not corrected for off-policy actions, which biases them when the behaviour policy differs much from the greedy policy; small $n$ (3 in Rainbow) keeps the bias small. When an episode terminates before $n$ steps, the sum is truncated and no bootstrap is added, with the discount power matching the actual number of steps.

**Distributional RL** learns the distribution of returns $Z(s,a)$ rather than only its mean. The distributional Bellman equation $Z(s,a)\overset{D}{=}R+\gamma Z(s',a')$ is a contraction in the Wasserstein metric for policy evaluation. C51 (Bellemare, Dabney, and Munos, 2017) represents the distribution on 51 fixed atoms between $V_{\min}$ and $V_{\max}$, projects the shifted and scaled target distribution onto the atoms, and minimizes cross-entropy; quantile regression DQN (QR-DQN) learns quantiles with the quantile Huber loss, avoiding fixed supports. Distributional learning often improves performance even when actions are chosen by the mean, probably because the richer target provides more learning signal and better representations; it also enables risk-sensitive control.

**Noisy networks** (Fortunato et al., 2018) replace $\epsilon$-greedy with learned parametric noise in the weights of the final layers, $w=\mu+\sigma\odot\epsilon$, letting the network learn how much to explore in each state and reduce noise where it is confident.

### Practical engineering

**Invalid actions.** Mask invalid actions before the maximum, both when acting and when building targets. For terminal rows, use the immediate reward without evaluating a masked maximum. Otherwise a row with every action masked can lead to $0\cdot(-\infty)$ and a NaN.

**Replay memory.** Storing one million transitions with both a current and a next stack of four grayscale $84\times84$ frames takes $10^6\cdot2\cdot4\cdot84^2=56{,}448{,}000{,}000$ byte-sized pixels. That is about 56.45 GB at one byte per pixel or 225.79 GB at four bytes per pixel. Consecutive stacks repeat frames. Store each incoming frame once and reconstruct stacks with indices, which takes approximately 7.06 GB at one byte per pixel if each transition adds one unique frame. Budget separately for metadata and episode starts. Reconstruction must never read old frames across a reset.

**Distributed actors.** Run multiple environment copies to collect transitions. Batch action selection so several environments can share one network call. Log the policy version alongside each transition. With prioritized replay, an actor can assign an initial priority, and the learner can update it after recomputing the TD error. Track how old the sampled data is and how many updates the learner makes per collected transition. These two quantities can change independently.

**Reading DQN training curves.** The TD loss is not a measure of progress: it can increase while the policy improves (as the agent discovers higher-value states, targets grow and errors grow with them) and decrease while the policy worsens (if values collapse toward a degenerate but self-consistent solution). Track evaluation returns with a near-greedy policy, average Q-values versus observed returns (to detect overestimation), the visitation of states, and the TD-error distribution.

### Beyond the max

Q-learning's target is itself an optimization over actions, which is easy for a few discrete actions and hard for continuous ones; continuous control methods (DDPG, TD3, SAC) learn a separate actor to approximate the argmax (Chapter 30). Soft Q-learning replaces the hard max with a log-sum-exp at temperature $\alpha$, $V(s')=\alpha\log\sum_{a'}\exp(Q(s',a')/\alpha)$, which corresponds to maximizing reward plus policy entropy; the hard max is brittle, since tiny value differences flip the greedy action, while the soft version yields a stochastic policy that degrades gracefully and explores. In offline RL, where no new data can be collected, the max in the target selects actions never seen in the data, whose values are pure extrapolation and are systematically overestimated; conservative Q-learning penalizes such values (Chapter 30).

## Mechanisms in depth: quantifying the biases of value-based control

The previous sections name the failure modes of value-based control: maximization bias, error compounding, stale targets and biased replay. Interviews often ask for the size of these effects, not only their names. This section computes them in cases small enough to solve exactly and connects each to the design choice that addresses it.

### Maximization bias on two actions, and how bootstrapping compounds it

Suppose two actions at $s'$ have equal true value $0$ and the estimates carry independent $\mathcal N(0,\sigma^2)$ errors. The maximum of two independent standard normals has mean $1/\sqrt\pi$, because $\max(X_1,X_2)=\frac{X_1+X_2}{2}+\frac{|X_1-X_2|}{2}$ and $X_1-X_2\sim\mathcal N(0,2)$ has mean absolute value $2/\sqrt\pi$. Hence

```math
\mathbb E\big[\max_a\hat Q(s',a)\big]=\frac{\sigma}{\sqrt\pi}\approx0.56\thinspace\sigma.
```

Even with only two actions the target is biased upward by more than half the noise level. The bias then enters through bootstrapping. In a chain where every state's target maximizes over noisy successors with bias $b$ per step, the fixed point of $\bar Q=b+\gamma\bar Q$ is $\bar Q=b/(1-\gamma)$. With $\sigma=1$ and $\gamma=0.99$, a per-step bias of $0.56$ accumulates to about 56 in the long run. This is a crude stationary calculation, since the noise level changes as learning proceeds, but it explains why small per-update biases become large value errors at long horizons.

Sutton and Barto's maximization-bias example makes the effect behavioural: an action leading to a state with many zero-mean but noisy actions looks attractive to Q-learning early in training, because the maximum of noisy estimates is positive, while double Q-learning quickly learns that the action is worthless.

### Why the double estimator tends to underestimate

Let $\hat Q_A$ and $\hat Q_B$ be independent unbiased estimates of $Q(s',\cdot)$. Selecting $a^\ast=\arg\max_a\hat Q_A(s',a)$ and evaluating with $\hat Q_B$ gives, by independence,

```math
\mathbb E\big[\hat Q_B(s',a^\ast)\big]=\mathbb E\big[Q(s',a^\ast)\big]\le\max_aQ(s',a).
```

The evaluation is unbiased *for the selected action*, but the selected action is a noisy choice and is sometimes worse than the best; hence the inequality. Overestimation is replaced by mild underestimation, which is usually less harmful because pessimistic errors do not attract the greedy policy. In Double DQN the online and target networks are not independent, since one is a lagged copy of the other, so the correction is partial; TD3's clipped double Q, which takes the minimum of two critics, deliberately biases downward for continuous control, where the actor's gradient ascent would otherwise exploit any optimistic error.

### Error propagation in approximate value iteration

Fitted Q iteration and DQN implement approximate value iteration: each phase regresses toward the Bellman target and incurs an approximation error. Suppose $\Vert Q_{k+1}-T^\ast Q_k\Vert_\infty\le\epsilon$ for every $k$. Since $T^\ast$ is a $\gamma$-contraction with fixed point $Q^\ast$,

```math
\Vert Q_{k+1}-Q^\ast\Vert_\infty\le\epsilon+\gamma\Vert Q_k-Q^\ast\Vert_\infty
\quad\Longrightarrow\quad
\limsup_k\Vert Q_k-Q^\ast\Vert_\infty\le\frac{\epsilon}{1-\gamma}.
```

A greedy policy with respect to a $Q$ within $\eta$ of $Q^\ast$ loses at most $2\eta/(1-\gamma)$ in value, by a one-step argument: in each state it picks an action whose true value is at most $2\eta$ below the best, and that per-step loss accumulates over the horizon. The resulting performance bound is of order $2\epsilon/(1-\gamma)^2$ (a sharper accounting gives a factor $2\gamma$ in place of $2$). The max-norm requirement is demanding: a regression fits errors in a weighted $L_2$ norm under the replay distribution, and states rarely visited can retain large errors. Analyses in weighted norms (Munos, 2007) replace $\epsilon$ by a weighted error multiplied by a *concentrability coefficient* measuring how much the distributions reached by greedy policies differ from the data distribution. That coefficient is exactly what offline RL (Chapter 30) must control.

### The soft maximum and its bounds

Soft Q-learning uses $V_\alpha(s)=\alpha\log\sum_a\exp(Q(s,a)/\alpha)$. For $K$ actions,

```math
\max_aQ(s,a)\le V_\alpha(s)\le\max_aQ(s,a)+\alpha\log K.
```

The lower bound holds because the sum contains the largest term; the upper bound because the sum has at most $K$ terms, each at most the largest. The gradient of $V_\alpha$ with respect to $Q(s,\cdot)$ is the softmax policy $\pi(a\mid s)\propto\exp(Q(s,a)/\alpha)$, which is the optimal policy for reward plus $\alpha$ times entropy. The soft Bellman operator remains a $\gamma$-contraction in the max norm because log-sum-exp is 1-Lipschitz in the max norm. Two practical consequences follow. The soft value exceeds the hard value by up to $\alpha\log K$ per step, which compounds to $\alpha\log K/(1-\gamma)$ in the value scale, so temperature and reward scale must be chosen together. And unlike the hard max, log-sum-exp is smooth: two nearly tied actions share probability instead of flipping the greedy choice between updates, which reduces the chattering of targets.

### Prioritized replay and the importance-weight correction

Uniform replay estimates the mean gradient over the buffer, $\frac1N\sum_i g_i$. Sampling transition $i$ with probability $P(i)$ with $P(i)>0$ for every buffer entry and weighting its gradient by $w_i=(NP(i))^{-\beta}$ gives, at $\beta=1$,

```math
\mathbb E_{i\sim P}\big[w_ig_i\big]=\sum_iP(i)\frac{1}{NP(i)}g_i=\frac1N\sum_ig_i,
```

the uniform-replay expectation, so prioritization then changes only the variance and the order of updates. With $\beta<1$, the expected update is tilted toward high-priority transitions, which speeds early learning but changes the fixed point. Annealing $\beta$ to 1 restores the uniform objective late in training. Dividing by the maximum over the entire buffer, held fixed during the draw, multiplies that expectation by a constant and caps the weights at one. Dividing by the maximum in the sampled minibatch makes the divisor random and dependent on the sampled transitions. With a one-transition minibatch the normalized weight is always one, so this version no longer corrects the sampling bias.

A two-transition example shows the variance trade-off. Suppose one transition has gradient $g_1=10$ and another $g_2=0$, so the uniform mean is $5$. Uniform sampling gives an estimate with variance $25$. Sampling transition 1 with probability $0.9$ and reweighting with $\beta=1$ gives values $10/(2\times0.9)$ and $0$, still with mean $5$ but variance about $2.8$. Prioritizing the large-error transition reduced variance here; with noisy rewards, large TD errors can be noise rather than useful signal, and the same mechanism concentrates updates on irreducible noise.

### The C51 projection preserves the mean inside the support

C51 represents a return distribution on atoms $z_j=V_{\min}+j\Delta z$. For a nonterminal transition a target atom has location $r+\gamma z_j$. For a terminal transition it has location $r$. Clip that location to the support and call the result $\hat z$. If it is exactly a grid atom, place all its probability mass $p$ there. Otherwise it falls strictly between adjacent atoms $z_l$ and $z_u=z_l+\Delta z$, and its mass is split linearly.

```math
m_l\mathrel{+}=p\frac{z_u-\hat z}{\Delta z},\qquad m_u\mathrel{+}=p\frac{\hat z-z_l}{\Delta z}.
```

The two coefficients sum to $(z_u-z_l)/\Delta z=1$, preserving mass. The split preserves the mean contribution because $z_l\frac{z_u-\hat z}{\Delta z}+z_u\frac{\hat z-z_l}{\Delta z}=\hat z$. Target atoms beyond the support are clipped to $V_{\min}$ or $V_{\max}$, which changes the mean. A support chosen too narrow for the game's returns therefore biases values and can hide a large-reward discovery; a support chosen too wide wastes resolution. Quantile methods avoid this design choice by learning locations instead of probabilities. The cross-entropy between projected target and prediction is not a Wasserstein distance; the contraction proof applies to the distributional operator itself, not to C51's projected cross-entropy update, which is one reason quantile regression was introduced.

### Target-network time constants

A Polyak update $\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$ makes $\theta^-$ an exponential moving average of past online parameters with weight $\tau(1-\tau)^k$ on the parameters $k$ updates ago. Its mean lag is $(1-\tau)/\tau$ updates, so $\tau=0.005$ corresponds to a lag of about 200 updates, comparable to a hard copy every few hundred steps. The two schemes are not identical: a hard copy produces piecewise-constant targets and a discrete jump at each copy, while Polyak averaging moves targets continuously. In both, a target that changes too quickly reintroduces the moving-target instability, and one that changes too slowly delays the propagation of value information by roughly the lag per bootstrapping step.

### A worked debugging question: diverging Q-values

A DQN agent's average predicted Q-value rises steadily to 500 while episode returns stay near 20 and the maximum achievable discounted return is about 30. The interviewer asks for a diagnosis plan. The gap between predicted values and the achievable range already identifies overestimation or divergence rather than slow learning. First check the target construction: a missing $(1-d)$ factor bootstraps through terminal states, and a target computed with the online network rather than the target network removes the main stabilizer. Then check the reward scale and the loss: unclipped large rewards with a squared loss produce large gradients. If the implementation is correct, compare Double DQN, which removes the selection bias, and reduce the replay ratio, since many gradient steps per transition amplify bootstrapping errors. Finally inspect which state-action pairs carry the largest values; if they are rarely visited or never taken by the behaviour policy, the cause is extrapolation in poorly covered regions, which is the deadly-triad mechanism rather than a coding error.

The answer should end with measurements that distinguish these explanations: the value of a fixed set of held-out states over time, the fraction of updates whose target uses actions absent from the data, and the correlation between predicted values and Monte Carlo returns from the current policy.

### Executable control checks

```python
# Control derivation checks: max bias, double estimator, soft max, PER correction, C51.
def control_derivation_checks():
    import numpy as np
    from scipy.integrate import quad
    phi = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    from math import erf
    cdf = lambda x: 0.5 * (1 + erf(x / np.sqrt(2)))
    emax = quad(lambda x: x * 2 * phi(x) * cdf(x), -12, 12)[0]   # density of the max of two
    assert abs(emax - 1 / np.sqrt(np.pi)) < 1e-9
    # Double estimator: exact expectation over a discretized pair of independent estimates.
    rng = np.random.default_rng(1)
    q = np.array([0., -.3]); A = q + rng.normal(size=(400000, 2)); B = q + rng.normal(size=(400000, 2))
    double = B[np.arange(len(A)), A.argmax(1)].mean(); single = A.max(1).mean()
    assert double < q.max() < single
    # Soft maximum bounds.
    Q, alpha = np.array([1., .9, -2.]), .5
    soft = alpha * np.log(np.exp(Q / alpha).sum())
    assert Q.max() <= soft <= Q.max() + alpha * np.log(3)
    # PER correction at beta = 1 and the two-transition variance example.
    g, P = np.array([10., 0.]), np.array([.9, .1])
    w = 1 / (2 * P)
    assert np.isclose((P * w * g).sum(), g.mean())
    var_per = (P * (w * g)**2).sum() - g.mean()**2
    assert np.isclose(var_per, .9 * (10 / 1.8)**2 - 25) and var_per < 25   # about 2.78 versus 25
    # Project each clipped location, preserving mass at exact grid points.
    def project_atoms(grid, locations, masses):
        projected = np.zeros(len(grid), dtype=float)
        for location, mass in zip(np.clip(locations, grid[0], grid[-1]), masses):
            upper = np.searchsorted(grid, location)
            if grid[upper] == location:
                projected[upper] += mass
            else:
                lower = upper - 1
                fraction = (location - grid[lower]) / (grid[upper] - grid[lower])
                projected[lower] += mass * (1 - fraction)
                projected[upper] += mass * fraction
        return projected

    grid = np.array([0.0, 1.0, 2.0])
    projected = project_atoms(grid, [0.25, 1.0, 3.0], [0.4, 0.3, 0.3])
    np.testing.assert_allclose(projected, [0.3, 0.4, 0.3])
    np.testing.assert_allclose(projected.sum(), 1)
    np.testing.assert_allclose(projected @ grid, 0.4 * 0.25 + 0.3 + 0.3 * 2)
    tau = .005
    assert np.isclose((1 - tau) / tau, 199)
    print('Control: E[max of two normals]', emax, 'double/single estimates', double, single,
          'soft value', soft, 'PER variance', var_per)
control_derivation_checks()
```

The Monte Carlo comparison of the double and single estimators uses a fixed seed and 400,000 draws; its inequality is far from the sampling error. The other checks are exact.

## Theory in depth: convergence, sample complexity and the deadly triad

The earlier sections give the conditions under which value-based control works and the devices that make deep versions stable. This section supplies the arguments behind them: why tabular Q-learning converges and how slowly it can do so, why undirected exploration fails exponentially, what the deadly triad looks like as a linear system, what fitted Q iteration needs from its function class, and why recent value-based agents train their critics by classification. Laboratories use their own generators and names prefixed `t28_`.

### Why tabular Q-learning converges

Write the update for the pair visited at time $t$ as

```math
Q_{t+1}(s,a)=(1-\alpha_t)Q_t(s,a)+\alpha_t\big[(T^\ast Q_t)(s,a)+w_t\big],\qquad w_t=r+\gamma\max_{a'}Q_t(s',a')-(T^\ast Q_t)(s,a),
```

with all other entries unchanged. The noise $w_t$ has zero conditional mean and conditional variance bounded by a constant times $1+\Vert Q_t\Vert_\infty^2$. This is *asynchronous* stochastic approximation of a max-norm contraction, and Tsitsiklis (1994) and Jaakkola, Jordan and Singh (1994) proved that it converges to the fixed point with probability 1 when every component is updated infinitely often and each component's steps satisfy the Robbins–Monro conditions.

*Proof sketch.* Let $\Delta_t=Q_t-Q^\ast$. Split $\Delta_t$ into a part driven by the contraction and a part driven by the noise. The noise part, $W_{t+1}=(1-\alpha_t)W_t+\alpha_tw_t$ componentwise, converges to zero by the martingale argument behind Robbins–Monro, because $\sum\alpha_t^2< \infty$ makes its accumulated variance finite and $\sum\alpha_t=\infty$ makes old noise decay. For the deterministic part, suppose $\Vert\Delta\Vert_\infty\le D_k$ from some time on. Each update replaces an entry by a convex combination of its old value and $T^\ast Q$, whose error is at most $\gamma D_k$ plus noise; since every entry is updated infinitely often with steps summing to infinity, every entry eventually falls below $\gamma'D_k$ for any $\gamma< \gamma'<1$. Iterating gives a sequence of boxes $D_{k+1}=\gamma'D_k\to0$. The bounded-iterates step and the handling of the noise inside each box are where the technical work lies. $\square$

SARSA's target evaluates the behaviour policy, which keeps changing, so its proof needs more: Singh et al. (2000) showed that SARSA converges to $Q^\ast$ when the behaviour policy is GLIE (every action tried infinitely often, greedy in the limit) and the steps satisfy the same conditions, because the evaluated policy converges to the greedy one and the target's bias vanishes with it. Neither proof says how fast.

### Step sizes and sample complexity

The step-size schedule decides the rate, and the textbook choice $\alpha_n=1/n$ (the visit count of the pair) is a poor one. Take a single state with one action, reward 1 and discount $\gamma$, so $Q^\ast=1/(1-\gamma)$. The update is deterministic, $Q_n=Q_{n-1}+\alpha_n(1+\gamma Q_{n-1}-Q_{n-1})$, so the error obeys

```math
Q_n-Q^\ast=\big(1-(1-\gamma)\alpha_n\big)(Q_{n-1}-Q^\ast).
```

With $\alpha_n=1/n$, the product $\prod_{n\le N}(1-(1-\gamma)/n)$ behaves like $N^{-(1-\gamma)}$: at $\gamma=0.99$ the error decays like $N^{-0.01}$, and halving it takes about $2^{100}$ times as many updates. The reason is that $1/n$ weights every past target equally, including the early ones computed from a badly wrong $Q$, and bootstrapping keeps feeding those back. Even-Dar and Mansour (2003) turned this into a general result: with linear steps $1/n$ the convergence time of Q-learning can be exponential in $1/(1-\gamma)$, while polynomial steps $1/n^\omega$ with $\frac12< \omega<1$ give a polynomial bound. *Rescaled linear* steps $\alpha_n=1/(1+(1-\gamma)n)$ make the product telescope,

```math
\prod_{n=1}^N\Big(1-\frac{1-\gamma}{1+(1-\gamma)n}\Big)=\prod_{n=1}^N\frac{1+(1-\gamma)(n-1)}{1+(1-\gamma)n}=\frac1{1+(1-\gamma)N},
```

so the bias decays like $1/((1-\gamma)N)$. This is the schedule (or a constant step tuned to the horizon) used in modern analyses.

With the best schedules, the tight sample complexity of synchronous Q-learning, in which every pair receives one generative-model sample per iteration, is $\vert S\vert\vert A\vert/((1-\gamma)^4\varepsilon^2)$ up to logarithmic factors for an entrywise $\varepsilon$-accurate $Q^\ast$ (Li, Cai, Chen et al., 2024), one factor of $1/(1-\gamma)$ more than the minimax rate $\vert S\vert\vert A\vert/((1-\gamma)^3\varepsilon^2)$ of Chapter 27. The extra factor is not an artefact of the proof: their lower bound shows that Q-learning itself needs it when there are at least two actions, because the max of noisy estimates over-estimates (the bias of the earlier "maximization bias" section) and the over-estimate propagates through the horizon. With a single action Q-learning reduces to TD, which is minimax optimal. Variance-reduced Q-learning (Wainwright, 2019), which recentres the updates around a reference $Q$ whose Bellman image is estimated from a large batch, attains the $(1-\gamma)^{-3}$ rate (abstract read).

The laboratory checks both statements. On the single state with $\gamma=0.99$, after 100,000 updates the error is $88.605$ with $1/n$ (the asymptotic formula $100\thinspace e^{-0.01(\ln N+0.5772)}$ gives $88.61$), $35.827$ with $1/n^{0.7}$ and $0.100$ with rescaled linear steps, equal to the closed form $100/(1+0.01\cdot10^5)$. On a random 10-state, 2-action MDP with $\gamma=0.95$ and reward noise of standard deviation $0.5$, synchronous Q-learning after 5,000 iterations has mean max-norm errors of $6.929$, $1.506$ and $0.097$ for the three schedules. Chapter 150 (SD) measures the complementary effect of constant steps, whose error floor scales like the square root of the step.

```python
# Step sizes for Q-learning: 1/n is exponentially slow in 1/(1-gamma); rescaled linear steps are not.
import numpy as np
def t28_step_size_checks():
    out = {}
    g = 0.99                                                   # one state, one action, reward 1: Q* = 100
    for name, step in (("1/n", lambda n: 1 / n), ("1/n^0.7", lambda n: 1 / n ** 0.7),
                       ("rescaled linear", lambda n: 1 / (1 + (1 - g) * n))):
        q = 0.0
        for n in range(1, 100001): q += step(n) * (1 + g * q - q)
        out[name] = abs(q - 1 / (1 - g))
    closed = (1 / (1 - g)) / (1 + (1 - g) * 100000)            # rescaled linear: error = Q* / (1 + (1-g) N) exactly
    # Synchronous Q-learning with a generative model on a random MDP, gamma = 0.95, noisy rewards.
    r = np.random.default_rng(2801); S, A, g2 = 10, 2, 0.95
    P = r.dirichlet(np.ones(S), size=(S, A)); R = r.uniform(size=(S, A)); cdf = P.cumsum(-1)
    Qs = np.zeros((S, A))
    for _ in range(3000): Qs = R + g2 * P @ Qs.max(1)
    syn = {}
    for name, step in (("1/n", lambda n: 1 / n), ("1/n^0.7", lambda n: 1 / n ** 0.7),
                       ("rescaled linear", lambda n: 1 / (1 + (1 - g2) * n))):
        errs = []
        for seed in range(5):
            rr = np.random.default_rng(seed); Q = np.zeros((S, A))
            for n in range(1, 5001):                           # every (s, a) gets one sample per iteration
                s2 = np.minimum((cdf < rr.random((S, A, 1))).sum(-1), S - 1)
                target = R + rr.normal(0, 0.5, (S, A)) + g2 * Q.max(1)[s2]
                Q += step(n) * (target - Q)
            errs.append(np.abs(Q - Qs).max())
        syn[name] = np.mean(errs)
    return out, closed, syn
t28_det, t28_closed, t28_syn = t28_step_size_checks()
print("one state, gamma 0.99, after 100,000 updates, |Q - Q*| (Q* = 100):", ", ".join("%s %.3f" % kv for kv in t28_det.items()), "; closed form for rescaled linear: %.3f" % t28_closed)
print("synchronous Q-learning, gamma 0.95, 5,000 iterations, mean max-error over 5 seeds:", ", ".join("%s %.3f" % kv for kv in t28_syn.items()))
assert abs(t28_det["rescaled linear"] - t28_closed) < 1e-6 and t28_det["1/n"] > 80
```

### Exploration needs direction: the combination lock

The earlier "Exploration" section says that $\varepsilon$-greedy can need exponentially many steps. The combination lock makes this exact. States $0,\ldots,n-1$ form a chain; in each state one of two actions (unknown to the agent) advances, the other resets to state 0, and the lock opens with reward 1 after the correct action in state $n-1$. An agent whose value estimates carry no information acts uniformly at random. Let $E_k$ be the expected number of steps to reach state $k$ from state 0. From state $k$, one step either advances (probability $\frac12$) or resets, after which the whole climb must be repeated, so $E_{k+1}=E_k+1+\frac12E_{k+1}$, that is $E_{k+1}=2E_k+2$ with $E_0=0$, giving

```math
E_n=2^{n+1}-2 .
```

A zero-initialised greedy Q-learner is exactly this random walk, since all estimates stay at zero until the first reward. Optimistic initialization changes the behaviour qualitatively: an untried action looks better than any tried one, so each wrong action is tried a bounded number of times and the agent sweeps the chain systematically in a number of steps polynomial in $n$. PAC-MDP algorithms make this a theorem. E3 (Kearns and Singh, 2002), R-max (Brafman and Tennenholtz, 2002) and MBIE (Strehl and Littman) treat insufficiently visited pairs as maximally rewarding and guarantee, with high probability, near-optimal behaviour on all but a polynomial number of steps; Strehl et al. (2006) gave a model-free version, delayed Q-learning. Regret-optimal versions of the same idea are developed in Chapter 31.

In the laboratory, over 20 random locks per length, the zero-initialised greedy agent needs on average 25, 468, 7,107 and 33,711 steps for lengths 4, 8, 12 and 14, tracking $2^{n+1}-2$ (30, 510, 8,190 and 32,766), while optimistic Q-learning needs 13, 44, 105 and 130, growing roughly quadratically.

```python
# A combination lock: undirected exploration needs exponentially many steps, optimism needs polynomially many.
import numpy as np
def t28_lock_steps(n, optimistic, seed, cap=2_000_000):
    r = np.random.default_rng(seed); g = 0.9
    Q = np.ones((n, 2)) if optimistic else np.zeros((n, 2))
    key = r.integers(0, 2, n)                                  # the correct action in each state is random
    s, steps = 0, 0
    while steps < cap:
        best = np.flatnonzero(Q[s] == Q[s].max()); a = r.choice(best)   # greedy, ties broken at random
        steps += 1
        if a == key[s]:
            if s == n - 1: return steps                           # reward 1: the lock opens
            s2, rew = s + 1, 0.0
        else:
            s2, rew = 0, 0.0                                     # a wrong action resets to the start
        Q[s, a] = rew + g * Q[s2].max()                          # deterministic environment, step size 1
        s = s2
    return cap
def t28_lock_checks():
    res = {}
    for n in (4, 8, 12, 14):
        res[n] = (np.mean([t28_lock_steps(n, False, k) for k in range(20)]),
                  np.mean([t28_lock_steps(n, True, k) for k in range(20)]))
    return res
t28_lock = t28_lock_checks()
for n, (rand, opt) in t28_lock.items():
    print("lock of length %2d: mean steps to first reward, zero-initialised greedy (= random) %9.0f, optimistic %5.0f;  2^(n+1) = %d, n(n+1)/2 = %d" % (n, rand, opt, 2 ** (n + 1), n * (n + 1) // 2))
```

### The deadly triad as a linear system

Linearize a Q-network around its current parameters, $Q_{\theta+\Delta}(x)\approx Q_\theta(x)+\nabla_\theta Q_\theta(x)^\top\Delta$, where $x=(s,a)$. A semi-gradient step on a batch drawn from a data distribution $d$ over pairs changes the parameters by $\Delta=\alpha\sum_jd(x_j)\nabla Q(x_j)\delta_j$, which changes the value at every pair $x_i$ by

```math
\Delta Q(x_i)=\alpha\sum_jK(x_i,x_j)\thinspace d(x_j)\thinspace\delta_j,\qquad K(x_i,x_j)=\nabla_\theta Q_\theta(x_i)^\top\nabla_\theta Q_\theta(x_j),
```

where $K$ is the empirical neural tangent kernel. Writing $D=\mathrm{diag}(d)$, expected Q-learning in function space is $Q\leftarrow Q+\alpha KD(T^\ast Q-Q)$, and around a fixed greedy policy $\pi$ the linear part is $Q\leftarrow Q-\alpha KD(I-\gamma P_\pi)Q+\text{const}$, where $P_\pi$ maps pairs to next pairs. For linear features $K=\Phi\Phi^\top$ and this is exactly linear semi-gradient Q-learning. Tabular learning is $K=I$, and $\Phi^\top D(I-\gamma P_\pi)\Phi$ is the matrix $A$ of Chapter 27.

**A sufficient condition for stability** (Achiam, Knight and Abbeel, 2019, give a condition of this kind; the version here is derived directly). The update map $U(Q)=Q+\alpha KD(T^\ast Q-Q)$ has max-norm Lipschitz constant at most

```math
\max_i\Big[\big\vert1-\alpha K_{ii}d_i\big\vert+\alpha\sum_{j\ne i}\vert K_{ij}\vert d_j+\alpha\gamma\sum_j\vert K_{ij}\vert d_j\Big],
```

because $T^\ast$ is a $\gamma$-contraction whose output enters through the $i$-th row of $KD$. If $\alpha K_{ii}d_i\le1$, this is below one exactly when

```math
(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i\qquad\text{for every pair }i .
```

The left side is how much an update elsewhere moves the value at pair $i$ (generalization), the right side how much an update at $i$ moves it toward its own target. Generalization must be small relative to self-update, the more so as $\gamma\to1$, and pairs that the data rarely visit (small $d_i$) are the first to violate it. Tabular learning ($K=I$) always satisfies it. The condition is sufficient, not necessary: deep Q-learning usually runs well outside it and relies on the eigenvalues of $KD(I-\gamma P_\pi)$ staying in the right half-plane, which on-policy weighting guarantees (Chapter 27) and off-policy weighting does not.

Three empirical phenomena fit this picture. Implicit under-parameterization (Kumar et al., 2020): repeated regression onto bootstrapped targets lowers the effective rank of the penultimate features, so $K$ becomes more nearly low-rank and its off-diagonal mass grows with training, and value-based agents lose expressivity as they train. Target networks (Chapter 27) move the question from the eigenvalues of $KD(I-\gamma P_\pi)$ to the contraction of a regularized regression map. Normalization layers bound the feature norms and therefore the kernel's entries: LayerNorm with weight decay is the ingredient that Gallici et al. (2024) prove makes TD convergent without a target network, and CrossQ (Bhatt et al., 2024) removes target networks in continuous control by careful use of batch normalization (abstract read).

The laboratory draws 300 random MDPs with 10 states, 2 actions and $\gamma=0.95$, each with four random features for its 20 pairs, a random greedy policy, and two weightings: the stationary distribution of the policy over pairs and a random off-policy distribution. The matrix $\Phi^\top D(I-\gamma P_\pi)\Phi$ has an eigenvalue in the left half-plane for none of the 300 on-policy weightings and for 3 of the 300 off-policy ones. On the first unstable draw, expected semi-gradient Q-learning (with the max, so the greedy policy may change) reaches values of $8.32\times10^5$ after 5,000 updates and $7.22\times10^{20}$ after 20,000. With the on-policy weighting of the same features it converges, but to values of $80.4$ although no true value can exceed $1/(1-\gamma)=20$: stability does not imply accuracy when four features must represent 20 values. An $\ell_2$ penalty of $0.01$ does not prevent divergence; $0.1$ bounds the values at $6.87$, and $1.0$ shrinks them to $0.421$, far below the true values.

```python
# Linearised deep Q-learning: stability is a property of K D (I - g P_pi); generalisation and off-policy data break it.
import numpy as np
def t28_kernel_checks():
    r = np.random.default_rng(2803); S, A, g = 10, 2, 0.95; m = S * A
    unstable = {"on-policy": 0, "off-policy": 0}; example = None; draws = 300
    for trial in range(draws):
        P = r.dirichlet(np.ones(S) * 0.3, size=(S, A)).reshape(m, S); R = r.uniform(size=m)
        pi = r.integers(0, A, S); Ppi = np.zeros((m, m))                # the greedy policy at the current Q
        for j in range(m):
            for s2 in range(S): Ppi[j, s2 * A + pi[s2]] += P[j, s2]
        w, v = np.linalg.eig(Ppi.T); d_on = np.abs(np.real(v[:, np.argmin(abs(w - 1))])); d_on /= d_on.sum()
        d_off = r.dirichlet(np.ones(m) * 0.3)
        Phi = r.normal(size=(m, 4))                                     # 4 features for 20 pairs: generalisation is forced
        for name, d in (("on-policy", d_on), ("off-policy", d_off)):
            Amat = Phi.T @ np.diag(d) @ (np.eye(m) - g * Ppi) @ Phi
            if np.linalg.eigvals(Amat).real.min() < 0:
                unstable[name] += 1
                if name == "off-policy" and example is None: example = (P, R, d, Phi, d_on)
    # Semi-gradient Q-learning (with the max) on the first unstable off-policy draw, expected updates, with a step
    # small enough for the regression part (0.2 / largest eigenvalue of Phi' D Phi); the on-policy weighting of the
    # same features and MDP is run for comparison, and then the off-policy run with an L2 penalty lam.
    P, R, d, Phi, d_on = example
    def run(dd, lam, iters=20000):
        alpha = 0.2 / np.linalg.eigvalsh(Phi.T @ np.diag(dd) @ Phi).max(); th = np.zeros(4); hist = []
        for t in range(iters):
            Q = Phi @ th; th = th + alpha * (Phi.T @ (dd * (R + g * P @ Q.reshape(S, A).max(1) - Q)) - lam * th)
            if t % 5000 == 4999: hist.append(np.abs(Phi @ th).max())
            if not np.isfinite(th).all(): break
        return hist
    return unstable, draws, run(d, 0.0), run(d_on, 0.0), {lam: run(d, lam)[-1] for lam in (0.01, 0.1, 1.0)}
t28_unst, t28_draws, t28_off, t28_on, t28_reg = t28_kernel_checks()
print("draws with an eigenvalue of Phi'D(I - g P_pi)Phi in the left half-plane, out of %d:" % t28_draws, t28_unst)
print("off-policy weighting, max|Q| at 5k/10k/15k/20k updates:", " / ".join("%.3g" % x for x in t28_off))
print("on-policy weighting, same features, max|Q| at 5k/10k/15k/20k updates:", " / ".join("%.3g" % x for x in t28_on))
print("off-policy with an L2 penalty, max|Q| after 20k updates:", {k: "%.3g" % v for k, v in t28_reg.items()})
assert t28_unst["on-policy"] == 0 and t28_unst["off-policy"] > 0 and t28_off[-1] > 100 * t28_off[0]
```

### What fitted Q iteration needs from the function class

Fitted Q iteration repeats $Q_{k+1}=\arg\min_{f\in\mathcal F}\sum_i\big(f(s_i,a_i)-r_i-\gamma\max_{a'}Q_k(s_i',a')\big)^2$ on a fixed dataset. Two assumptions on the class $\mathcal F$ are distinguished. *Realizability*: $Q^\ast\in\mathcal F$. *Bellman completeness*: $T^\ast f\in\mathcal F$ for every $f\in\mathcal F$, so that each regression has a target inside the class. Under completeness and a concentrability condition on the data, finite-sample bounds take the shape

```math
\Vert Q^\ast-Q^{\pi_K}\Vert_{1,\rho}\le\frac{2\gamma}{(1-\gamma)^2}\thinspace C^{1/2}\thinspace\max_k\Vert Q_{k+1}-T^\ast Q_k\Vert_{2,\mu}+O(\gamma^K),
```

where $\mu$ is the data distribution, $\rho$ the distribution on which performance is measured, and $C$ a concentrability coefficient bounding how much the state–action distributions reachable by policies differ from $\mu$ (Munos, 2007; Munos and Szepesvári, 2008; stated in this form from the standard references, with the constants depending on the version). The regression error term is bounded by the usual estimation error for $\mathcal F$, of order $\sqrt{\log\vert\mathcal F\vert/n}$ for a finite class. Realizability alone is not known to suffice: Chen and Jiang (2019) showed that information-theoretic hardness arises without such assumptions, and Wang, Foster and Kakade (2020) proved an exponential-in-horizon lower bound for offline evaluation even with linear realizability and good feature coverage (Chapter 30). Completeness is not monotone in the class: enlarging $\mathcal F$ can break it. This is why the error-propagation result of the earlier section is stated with a max-norm assumption, and why "the network is big enough to represent $Q^\ast$" is not an argument that fitted Q iteration will find it.

### Value learning as classification

Several 2023–2025 agents train the critic with a cross-entropy loss over a histogram of values instead of a squared error. With bin edges $v_{\min}=e_0< \cdots< e_B=v_{\max}$, centres $z_i$ and logits $\ell$, the prediction is $`\hat Q=\sum_i\mathrm{softmax}(\ell)_iz_i`$. A scalar target $y$, clipped to the support, is turned into a target histogram. The two-hot encoding puts mass on the two bins around $y$ (as in C51's projection, which preserves the mean). HL-Gauss (Imani and White, 2018) integrates a Gaussian $\mathcal N(y,\sigma^2)$ over each bin, $p_i(y)=\Phi_{\mathcal N}((e_i-y)/\sigma)-\Phi_{\mathcal N}((e_{i-1}-y)/\sigma)$, renormalized, with $\sigma$ near three quarters of a bin width. The loss is $`-\sum_ip_i(y)\log\mathrm{softmax}(\ell)_i`$.

Three properties follow directly. The mean of the target histogram equals $y$ for targets inside the support (up to the truncation of the Gaussian at the edges), so the loss still estimates a mean: the cross-entropy minimizer over a batch is the average target histogram, whose mean is the average target. The gradient with respect to the logits is $\mathrm{softmax}(\ell)-p(y)$, whose $\ell_1$ norm is at most 2 whatever the size of the error, whereas the squared-error gradient grows linearly with it; large, noisy or non-stationary bootstrapped targets therefore produce bounded updates. And the smoothing spreads each target over neighbouring bins, a form of label smoothing that ties nearby values together. Farebrother et al. (2024) reported that replacing regression by categorical cross-entropy improved performance and scalability across Atari with Soft MoE and ResNets, robotic manipulation with Q-transformers, chess without search and a language-agent task, and attributed the benefit mainly to robustness to noisy targets and non-stationarity (abstract read). The cost is a support that must be chosen in advance, as with C51, which reward normalization or symlog transforms make manageable.

In the laboratory, with 51 bins on $[-10,10]$, the projected target's mean differs from the target by at most $1.88\times10^{-6}$ over $[-8,8]$, and a target of 25 is clipped and read back as $9.73$. For targets 1, 5 and 9 against a prediction near 0, the squared-error gradient grows from $2.04$ to $18.04$, while the cross-entropy gradient's $\ell_1$ norm stays between $1.799$ and $1.833$. For 2,000 heavy-tailed targets (Student $t$ with 3 degrees of freedom, shifted to mean 2, restricted to the support), the cross-entropy optimum's mean, $1.9812$, equals the mean of the targets.

```python
# Value regression as classification (HL-Gauss): the projected target keeps the mean, and the loss gradient is bounded.
import numpy as np
from math import erf, sqrt
def t28_hlgauss_checks():
    vmin, vmax, nb = -10.0, 10.0, 51
    edges = np.linspace(vmin, vmax, nb + 1); centres = (edges[:-1] + edges[1:]) / 2
    sigma = 0.75 * (edges[1] - edges[0])                         # smoothing of about 0.75 bin widths
    cdf = np.vectorize(lambda x: 0.5 * (1 + erf(x / sqrt(2))))
    def project(y):                                             # probability mass of N(y, sigma^2) in each bin, renormalised
        p = cdf((edges[1:] - y) / sigma) - cdf((edges[:-1] - y) / sigma); return p / p.sum()
    mean_err = max(abs(project(y) @ centres - y) for y in np.linspace(-8, 8, 161))
    clipped = project(np.clip(25.0, vmin, vmax)) @ centres       # targets are clipped to the support first
    # Gradients with respect to the output for one sample whose target is far from the prediction.
    r = np.random.default_rng(2804); logits = r.normal(size=nb) * 0.1
    q = np.exp(logits - logits.max()); q /= q.sum(); pred = q @ centres
    rows = []
    for y in (1.0, 5.0, 9.0):
        g_ce = q - project(y)                                    # d(cross-entropy)/d(logits)
        rows.append((y, 2 * abs(pred - y), np.abs(g_ce).sum()))
    # The cross-entropy minimiser over a batch of targets is the average projected histogram, whose mean is the
    # average of the (in-support) targets: classification still estimates the mean.
    ys = r.standard_t(3, size=2000) + 2.0; ys = ys[np.abs(ys) < 8]
    qbar = np.mean([project(y) for y in ys], 0)
    return mean_err, clipped, rows, qbar @ centres, ys.mean()
t28_merr, t28_clip, t28_rows, t28_cemean, t28_ymean = t28_hlgauss_checks()
print("max |mean of projected target - target| over [-8, 8]: %.2e; a target of 25 is read back as %.2f" % (t28_merr, t28_clip))
for y, gm, gc in t28_rows: print("target %.0f: |d MSE / d prediction| = %.2f, ||d CE / d logits||_1 = %.3f" % (y, gm, gc))
print("cross-entropy optimum's mean %.4f vs mean of the in-support targets %.4f" % (t28_cemean, t28_ymean))
assert t28_merr < 1e-3 and all(gc <= 2 for _, _, gc in t28_rows) and abs(t28_cemean - t28_ymean) < 1e-3
```

### Scaling value-based deep RL, 2023–2025

For a decade, larger critics tended to make value-based agents worse, an observation consistent with the triad analysis above: more capacity with more gradient steps per sample amplifies generalization across pairs and the rank collapse of features. A set of 2023–2025 results reversed this in specific settings, by combining capacity with regularization and normalization rather than by a new objective. BBF (Schwarzer et al., 2023) reached super-human performance on the Atari 100K benchmark by scaling the value network together with a set of design choices that make the scaling sample-efficient (abstract read; Chapter 152 discusses the resets and plasticity interventions used in this line of work). Soft mixtures of experts made value networks parameter-scalable on Atari (Obando-Ceron et al., 2024). SimBa (Lee et al., 2024) injected a simplicity bias through observation normalization, a residual feed-forward block and LayerNorm, and scaled SAC and other algorithms on continuous-control suites; BRO (Nauman et al., 2024) found that strong regularization lets critics scale and reported near-optimal policies on the Dog and Humanoid tasks. PQN (Gallici et al., 2024) removed the replay buffer and target network in favour of LayerNorm and vectorized environments. Wang et al. (2025) trained networks of up to 1,000 layers for self-supervised goal-conditioned RL and reported new goal-reaching capabilities with depth. All of these are empirical findings on benchmark suites; the common thread, normalized features and controlled effective learning rates, is what the linearized analysis predicts, but no theory yet explains when value-based RL scales.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# Cliff walking: 4x12 grid, start bottom-left, goal bottom-right, cliff in between.
Hc, Wc = 4, 12; start, goal = (3, 0), (3, 11)
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
def step(s, a):
    r, c = s[0] + moves[a][0], s[1] + moves[a][1]
    r, c = min(max(r, 0), Hc - 1), min(max(c, 0), Wc - 1)
    if r == 3 and 0 < c < 11: return start, -100.0, False      # fell off the cliff
    return (r, c), -1.0, (r, c) == goal

def run(method, episodes=500, alpha=0.5, eps=0.1, gamma=1.0):
    Q = np.zeros((Hc, Wc, 4)); returns = []
    act = lambda s: rng.integers(4) if rng.random() < eps else int(Q[s].argmax())
    for _ in range(episodes):
        s, a, G, done = start, None, 0.0, False
        a = act(s)
        while not done:
            s2, r, done = step(s, a); G += r
            a2 = act(s2)
            if method == "sarsa": target = r + (0 if done else gamma * Q[s2][a2])
            else: target = r + (0 if done else gamma * Q[s2].max())
            Q[s][a] += alpha * (target - Q[s][a]); s, a = s2, a2
        returns.append(G)
    return Q, np.mean(returns[-100:])
def greedy_path_rows(Q):
    s, rows = start, []
    for _ in range(50):
        s, _, done = step(s, int(Q[s].argmax())); rows.append(s[0])
        if done: break
    return rows
Qs, ret_s = run("sarsa"); Qq, ret_q = run("q")
print(f"online return (last 100): SARSA {ret_s:.1f}, Q-learning {ret_q:.1f}")
print("greedy path min row: SARSA", min(greedy_path_rows(Qs)), " Q-learning", min(greedy_path_rows(Qq)),
      " (Q-learning hugs the cliff edge at row 2; SARSA takes a safer, higher route)")

# Overestimation of max over noisy estimates, and the double estimator.
K, sigma, trials = 10, 1.0, 100000
noise_a = rng.normal(0, sigma, (trials, K)); noise_b = rng.normal(0, sigma, (trials, K))
single = noise_a.max(1).mean()
double = noise_b[np.arange(trials), noise_a.argmax(1)].mean()
print(f"true max value 0; single estimator bias {single:.3f}; double estimator bias {double:.3f}")

# A compact DQN with a target network, replay, Double-DQN targets, and Huber loss on a chain MDP.
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
N_STATES = 10                                   # move left/right; reward 1 at the right end, 0.01 at the left end
def env_step(s, a):
    s2 = max(0, min(N_STATES - 1, s + (1 if a == 1 else -1)))
    if s2 == N_STATES - 1: return s2, 1.0, True
    if s2 == 0: return s2, 0.01, True
    return s2, 0.0, False
onehot = lambda s: F.one_hot(torch.tensor(s), N_STATES).float()
q = nn.Sequential(nn.Linear(N_STATES, 64), nn.ReLU(), nn.Linear(64, 2)); q_targ = nn.Sequential(nn.Linear(N_STATES, 64), nn.ReLU(), nn.Linear(64, 2))
q_targ.load_state_dict(q.state_dict()); opt = torch.optim.Adam(q.parameters(), 1e-3)
buffer, gamma, eps = [], 0.95, 1.0
for ep in range(400):
    s, done, t = N_STATES // 2, False, 0
    while not done and t < 50:
        a = rng.integers(2) if rng.random() < eps else int(q(onehot(s)).argmax())
        s2, r, done = env_step(s, a); buffer.append((s, a, r, s2, float(done))); s = s2; t += 1
        if len(buffer) >= 64:
            batch = [buffer[i] for i in rng.integers(0, len(buffer), 64)]
            S, A, Rw, S2, D = map(np.array, zip(*batch))
            S, S2 = torch.stack([onehot(x) for x in S]), torch.stack([onehot(x) for x in S2])
            with torch.no_grad():
                a_star = q(S2).argmax(1)                                   # online network selects
                y = torch.tensor(Rw).float() + gamma * (1 - torch.tensor(D).float()) * q_targ(S2).gather(1, a_star[:, None]).squeeze(1)
            pred = q(S).gather(1, torch.tensor(A)[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(pred, y); opt.zero_grad(); loss.backward(); opt.step()
    eps = max(0.05, eps * 0.99)
    if ep % 20 == 0: q_targ.load_state_dict(q.state_dict())                # hard target update
with torch.no_grad():
    V = q(torch.eye(N_STATES)).max(1).values.numpy()
true_V = np.array([0.0] + [gamma ** (N_STATES - 2 - i) for i in range(1, N_STATES - 1)] + [0.0])
print("learned V:", V[1:-1].round(3)); print("true V*:  ", true_V[1:-1].round(3))
```

### Build a replay target at the end of an episode

Let the discount be $0.9$. A three-step replay buffer sees rewards 1 and 2 and then a time limit interrupts a continuing task. The first replay item sums $1+0.9\cdot2=2.8$. Its bootstrap uses the saved final observation with a multiplier of $0.9^2=0.81$. The second item contains reward 2 and still bootstraps, now with multiplier $0.9$. At a true terminal those two reward sums stay the same and both bootstrap multipliers are zero. Neither item includes rewards from the next episode.

For Double DQN, suppose the online scores at the saved observation are $(2,5,99)$ while the target network gives $(7,3,200)$. The third action is invalid. The online network chooses action 1, using zero-based indices, and the target network gives it value 3. That makes the first replay target $2.8+0.81\cdot3=5.23$. Maximizing the target network independently would use 7 and produce 8.47. Reading the reset observation would evaluate an unrelated state.

```python
import numpy as np

discount = 0.9
rewards = [1, 2]
online = np.array([2, 5, 99])
target = np.array([7, 3, 200])
valid = np.array([True, True, False])
selected = np.where(valid, online, -np.inf).argmax()
assert selected == 1
made_targets = []
for terminated in (False, True):
    targets = []
    for start in range(len(rewards)):
        remaining = rewards[start:]
        total = sum(discount ** i * r for i, r in enumerate(remaining))
        if not terminated:
            total += discount ** len(remaining) * target[selected]
        targets.append(total)
    made_targets.append(targets)
np.testing.assert_allclose(made_targets, [[5.23, 4.7], [2.8, 2.0]])
```

**How to draw a prioritized replay item.** Store nonnegative sampling weights at the leaves of a binary sum tree. Each internal node holds the sum of its children's weights. For weights $(1,3,2,4)$, the total is 10. Draw $u$ uniformly in $[0,10)$. Go left if $u$ is less than the left subtree sum. Otherwise subtract that sum and go right. The leaf intervals are $[0,1)$, $[1,4)$, $[4,6)$, $[6,10)$, so $u=6$ reaches the last leaf. Replacing the second weight by 5 increases the root to 12. On a balanced tree, each update or draw walks one path of logarithmic length. A uniform reservoir gives the same inclusion probability to all stream items. This tree instead draws from the retained items in proportion to their current weights.

## Interview questions with model answers

**"SARSA versus Q-learning?"** SARSA is on-policy, bootstrapping from the action the behaviour policy takes, so it learns the value of the exploring policy; Q-learning is off-policy, bootstrapping from the greedy action, so its target uses the greedy policy even when the data comes from an exploring policy. Convergence of tabular Q-learning requires repeated coverage of each state-action pair and suitable decreasing step sizes. On cliff walking SARSA learns a safer path during $\epsilon$-greedy training.

**"Why does Q-learning overestimate, and how does Double Q-learning help?"** The max of noisy estimates is biased upward (Jensen), and bootstrapping propagates the bias. Using one estimator to select and an independent one to evaluate removes the selection bias.

**"Why does DQN need a target network and replay?"** Replay decorrelates samples and reuses data; the target network keeps regression targets fixed for many steps, so the network does not chase its own moving predictions.

**"What is the deadly triad?"** Bootstrapping, function approximation, and off-policy training together can diverge, because generalization spreads errors to states whose values feed targets, and off-policy sampling may never correct them.

**"What do dueling networks and prioritized replay change?"** Dueling changes the architecture, learning a state value shared across actions plus mean-centred advantages; prioritized replay changes the sampling distribution toward high TD-error transitions, corrected by importance weights.

**"The TD loss is going up. Is training failing?"** Not necessarily; targets grow as the agent finds better states. Judge progress by evaluation returns and by comparing predicted Q-values with observed returns.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Value-based deep RL is a common depth topic; interviewers ask for quantitative versions of the standard explanations (how large is the overestimation, what does the importance weight correct) and for the conditions under which the algorithms are guaranteed to work.

**Q1 (stats). "Quantify the overestimation bias of the max operator, and show that the double estimator removes it."** Suppose all ten actions have true value $0$ and the estimates are independent with noise $\mathcal{N}(0,1)$. Then $\mathbb{E}[\max_a\hat Q(a)]$ is the expected maximum of ten standard normals, about $1.54$, although $\max_aQ(a)=0$. In general $\mathbb{E}[\max_a\hat Q_a]\ge\max_a\mathbb{E}[\hat Q_a]$ by Jensen's inequality, since the max is convex, and the gap grows with noise and with the number of actions. Q-learning bootstraps from $\max_a\hat Q(s',a)$, so the bias propagates and compounds through the Bellman backups. The double estimator selects the action with one estimate and evaluates it with an independent one, $\hat Q_B(\arg\max_a\hat Q_A(a))$; since the selection is independent of the evaluation noise, the expectation equals the true value of the selected action, which is at most the true maximum, so the estimator is unbiased in this example and slightly pessimistic in general. Double DQN uses the online network to select and the target network to evaluate, which are not independent but reduce the bias substantially in practice.

**Q2 (math). "Under what conditions does tabular Q-learning converge to $Q^\ast$?"** Watkins and Dayan (1992) proved convergence with probability one if every state–action pair is visited infinitely often, the step sizes for each pair satisfy $\sum_t\alpha_t=\infty$ and $\sum_t\alpha_t^2< \infty$, and rewards are bounded. The behaviour policy can be anything that satisfies the visitation condition, because Q-learning is off-policy: it estimates the greedy policy's values from any data. The proof views the update as a stochastic approximation of the Bellman optimality operator, a contraction (Chapter 27, Q1). With a constant step size, as used in practice, Q-learning converges only to a neighbourhood. For the agent's own behaviour to become optimal, exploration must also decay appropriately ("greedy in the limit with infinite exploration," GLIE), for example $\epsilon_t=1/t$. None of these guarantees survives function approximation in general (Q4).

**Q3 (depth). "Why does prioritized experience replay need importance-sampling weights?"** Prioritized replay samples transition $i$ with probability $P(i)\propto p_i^\alpha$, where $p_i$ is the magnitude of its last TD error plus a small constant, so the agent replays surprising transitions more often. The expected update is then taken under $P$ instead of the uniform distribution over the buffer, which changes the fixed point the updates converge to: transitions with large errors are effectively up-weighted in the loss. At $\beta=1$, weighting by $1/(NP(i))$ recovers the uniform expected gradient if every $P(i)$ is positive. Normalizing by a fixed buffer-wide maximum changes that gradient by a common scale. Normalizing by the current minibatch maximum can change the expectation itself. Schaul et al. (2016) anneal $\beta$ from about $0.4$ to $1$ over training, accepting bias early, when the policy and targets change quickly anyway, and removing it near convergence. Without the correction, prioritization can hurt stability, especially with stochastic rewards, where large TD errors reflect noise rather than learnable signal.

**Q4 (math). "Give an example where off-policy TD with linear function approximation diverges."** Baird's counterexample is the classic one: seven states with linear value features, zero rewards, so the true values are zero and representable, and an off-policy distribution of updates. Semi-gradient TD updates with any positive step size make the weights grow without bound. A simpler two-state example (Tsitsiklis and Van Roy) has values $w$ and $2w$ for two states with a transition from the first to the second and zero reward: updating only the first state with TD gives $w\leftarrow w+\alpha(\gamma2w-w)=w(1+\alpha(2\gamma-1))$, which diverges for $\gamma>1/2$ because the update at the first state keeps increasing the shared weight that also raises the target. The cause is the combination of function approximation, bootstrapping, and off-policy updates, the "deadly triad"; with on-policy sampling, linear TD converges, and gradient-TD methods (GTD, TDC) converge off-policy by minimizing the projected Bellman error with a second set of weights.

**Q5 (depth). "Which components of Rainbow matter most?"** Rainbow (Hessel et al., 2018) combined six extensions of DQN: double Q-learning, prioritized replay, dueling networks, multi-step returns, distributional RL (C51), and noisy networks for exploration. Its ablation over 57 Atari games found that removing prioritized replay or multi-step returns caused the largest drops in median performance, distributional learning came next and mattered most later in training, while removing double Q-learning or dueling had smaller effects in the combination. Multi-step returns propagate reward faster, at the cost of an uncorrected off-policy bias, since the $n$-step return uses actions from older policies in the buffer; with small $n$ such as 3 the bias is tolerable. Such ablations depend on the benchmark and implementation details, so the honest answer is that the combination was greater than the parts and that the ranking may not transfer to other domains.

**Q6 (depth). "What is distributional RL, and why might it help even if you act on the mean?"** Distributional RL learns the full distribution of returns $Z(s,a)$, with the distributional Bellman equation $Z(s,a)\overset{D}{=}R+\gamma Z(S',A')$, instead of its mean. C51 represents the distribution on 51 fixed atoms and projects the shifted and scaled target onto them, minimizing a cross-entropy; QR-DQN learns quantiles with the quantile regression loss; IQN samples quantile levels. Acting on the mean gives the same greedy policy in principle, so the benefits are attributed to better representation learning: predicting many statistics of the return provides a richer auxiliary signal and more stable gradients than predicting one number. Distributional estimates also enable risk-sensitive policies (acting on a lower quantile) and were found to correspond to dopamine responses in the brain (Dabney et al., 2020). The distributional Bellman operator is a contraction in the Wasserstein metric but not in KL, which is why the projection step is needed for categorical representations.

**Q7 (debugging). "Your DQN agent learns well and then performance collapses late in training. What do you check?"** Possible causes: divergence of Q-values from the deadly triad, visible as Q estimates growing far beyond plausible returns ($R_{\max}/(1-\gamma)$ bounds them); a target network updated too often or with too large a Polyak coefficient; a replay buffer whose contents have become too narrow because the policy is nearly deterministic, so the network overfits recent data and forgets (catastrophic forgetting of rarely visited states); loss of plasticity, in which the network's ability to fit new targets decays, associated with dormant ReLU units and growing weight norms (resetting the last layers periodically, as in "primacy bias" work, restores it); and learning-rate or optimizer issues such as Adam's $\epsilon$ interacting with small gradients. Log the mean predicted Q against actual returns, the TD error distribution, the fraction of dormant units, and performance of the greedy policy with fixed seeds, and compare with a run that uses a larger buffer or more frequent evaluation.

**Q8 (breadth). "Why can't you use DQN directly for continuous actions?"** DQN acts and bootstraps through $\max_aQ(s,a)$. With a finite action set, the network outputs one value per action and the max is a cheap comparison. With continuous actions, the max is an optimization problem over the action space for every state, at every step, both for acting and for computing targets. Discretizing each of $d$ action dimensions into $k$ values gives $k^d$ actions, intractable for robotic control with $d=7$ and fine resolution. Alternatives are to learn a policy that approximately maximizes $Q$ (DDPG, TD3, SAC, Chapter 30), to restrict $Q$ to a form whose maximum is analytic (normalized advantage functions use a quadratic in the action), or to optimize the action by sampling (QT-Opt uses the cross-entropy method, which works for low-dimensional actions).

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: overestimation of the max and the double estimator.
k, n = 10, 400_000
QA = rng.standard_normal((n, k)); QB = rng.standard_normal((n, k))
print("Q1 E[max of 10 N(0,1)]:", round(QA.max(1).mean(), 4), " double estimator mean:", round(QB[np.arange(n), QA.argmax(1)].mean(), 4))

# Q2: tabular Q-learning with decaying step sizes on a random MDP converges to Q*.
S, A, g = 6, 2, 0.9; P = rng.random((S, A, S)); P /= P.sum(-1, keepdims=True); R = rng.random((S, A))
Qs = np.zeros((S, A))
for _ in range(3000): Qs = R + g * P @ Qs.max(1)
Q = np.zeros((S, A)); counts = np.zeros((S, A)); s = 0
for t in range(400_000):
    a = rng.integers(A)                                   # uniformly random behaviour policy (off-policy)
    s2 = rng.choice(S, p=P[s, a]); counts[s, a] += 1; alpha = 1 / counts[s, a] ** 0.7
    Q[s, a] += alpha * (R[s, a] + g * Q[s2].max() - Q[s, a]); s = s2
print("Q2 max |Q - Q*| after 400k steps:", round(np.abs(Q - Qs).max(), 4))

# Q3: importance weights with beta = 1 make the prioritized expected update equal the uniform one.
N = 1000; td = np.abs(rng.standard_normal(N)) + 1e-3; grads = rng.standard_normal(N)
p = td ** 0.6; P_ = p / p.sum(); w = (1 / (N * P_)) ** 1.0
print("Q3 uniform mean grad:", round(grads.mean(), 6), " prioritized with IS:", round(np.sum(P_ * w * grads), 6), " without IS:", round(np.sum(P_ * grads), 6))

# Q4: two-state divergence of off-policy semi-gradient TD (values w and 2w).
for gamma in (0.4, 0.6):
    w = 1.0
    for _ in range(200): w += 0.1 * (gamma * 2 * w - w)
    print(f"Q4 gamma={gamma}: w after 200 updates = {w:.3e}")
```

**Q9 (math). "Why can Q-learning with step size $1/n$ be hopelessly slow?"** On one state with reward 1, the error obeys $e_n=(1-(1-\gamma)/n)e_{n-1}$, so $e_N\approx e_0N^{-(1-\gamma)}$; at $\gamma=0.99$, 100,000 updates leave 88.6 of an initial error of 100. The step $1/n$ averages all past targets equally, and the early ones were computed from a wrong $Q$ that bootstrapping keeps reusing. Even-Dar and Mansour showed the convergence time can be exponential in $1/(1-\gamma)$; polynomial steps $1/n^\omega$ ($\frac12< \omega<1$) or rescaled linear steps $1/(1+(1-\gamma)n)$, for which the error is exactly $e_0/(1+(1-\gamma)N)$ here, fix it. The follow-up is the sample complexity: even with good steps, Q-learning needs $\vert S\vert\vert A\vert/((1-\gamma)^4\varepsilon^2)$ samples, one horizon factor more than model-based planning or variance-reduced Q-learning.

**Q10 (math). "Derive the expected time for a random agent to open a combination lock of length $n$, and say what fixes it."** With $E_k$ the expected steps to first reach state $k$, $E_{k+1}=E_k+1+\frac12E_{k+1}$, so $E_n=2^{n+1}-2$. Dithering exploration ($\varepsilon$-greedy, Boltzmann with flat values, a zero-initialized greedy learner) behaves like this walk until it first sees a reward. Optimism (optimistic initialization, count bonuses, R-max) makes untried actions attractive, so the agent tries each wrong action a bounded number of times and opens the lock in polynomially many steps (130 against 33,711 at $n=14$ in the laboratory). The general statements are the PAC-MDP bounds of E3, R-max and delayed Q-learning, and the regret bounds of Chapter 31.

**Q11 (depth). "Explain the deadly triad with a formula, not a slogan."** Linearize the network: a semi-gradient step moves the values by $\alpha KD\delta$, with $K$ the neural tangent kernel over state–action pairs and $D$ the data weighting, so expected Q-learning is $Q\leftarrow Q+\alpha KD(T^\ast Q-Q)$. Tabular learning ($K=I$) is a max-norm contraction. With generalization, a sufficient condition is $(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i$ for every pair: the influence of updates elsewhere on a pair's value must be small compared with its own update, and rarely visited pairs fail first. Beyond that condition, stability depends on whether $KD(I-\gamma P_\pi)$ keeps its eigenvalues in the right half-plane; on-policy weighting guarantees it for a fixed policy, off-policy weighting does not. Each leg of the triad enters the formula: function approximation through $K$, bootstrapping through $\gamma P_\pi$, off-policy data through $D$. Remedies act on one factor: target networks and regularization change the map, LayerNorm bounds $K$, more on-policy data changes $D$, $n$-step returns weaken the bootstrapped term.

**Q12 (depth). "Why do recent agents train value functions with a classification loss?"** The critic predicts a histogram over value bins and is trained with cross-entropy against a two-hot or Gaussian-smoothed (HL-Gauss) encoding of the clipped target. The mean of the target histogram equals the target inside the support, so the estimate is still of a mean, but the gradient with respect to the logits is bounded in $\ell_1$ norm by 2, whereas the squared-error gradient grows with the error. Bootstrapped targets are noisy and non-stationary, and bounded updates make large networks easier to train; Farebrother et al. (2024) reported gains across Atari, robotics, chess and a language-agent task and attributed them mainly to this robustness. The costs are a fixed support, which requires reward scaling or a transform, and the loss of the ability to represent values outside it.

## Exercises

**Exercise 28.1.** Show that Expected SARSA with a greedy target policy reduces to Q-learning.

*Solution.* If $\pi$ is greedy, $\sum_{a'}\pi(a'\mid s')Q(s',a')=\max_{a'}Q(s',a')$.

**Exercise 28.2.** Ten actions all have true value 0, and estimates have independent $\mathcal{N}(0,1)$ errors. Estimate the bias of the max.

*Solution.* The expected maximum of 10 standard normals is about 1.54; the simulation above confirms it.

**Exercise 28.3.** In prioritized replay with $\alpha=0.6$, three transitions have TD errors 2, 1, and 0.1 (with $\epsilon=0$). What are their sampling probabilities and their importance weights with $\beta=1$, normalized by the maximum weight?

*Solution.* Priorities $2^{0.6}=1.516$, $1$, $0.1^{0.6}=0.251$, sum $2.767$, so $P=(0.548,0.361,0.091)$. Weights $(3P)^{-1}=(0.608,0.923,3.67)$, normalized by the max: $(0.166,0.251,1.0)$.

**Exercise 28.4.** Why is Q-learning off-policy without importance sampling while $n$-step Q-learning is not?

*Solution.* The one-step target conditions on $(s,a)$ and evaluates the greedy policy at $s'$ explicitly; it involves no later actions. An $n$-step target sums rewards produced by the behaviour policy's actions at steps $t+1,\ldots,t+n-1$, which would require importance weights (or truncated corrections) to evaluate the greedy policy.

**Exercise 28.5.** Compute the memory of a one-million-transition Atari replay buffer that stores each $84\times84$ frame once as uint8, plus actions, rewards, and done flags.

*Solution.* About $10^6\times7{,}056$ bytes $\approx7.1$ GB for frames, plus a few megabytes for the rest; storing stacks of four float32 frames for both $s$ and $s'$ would need $10^6\cdot2\cdot4\cdot7056\cdot4\approx226$ GB.

**Exercise 28.6.** Show that with rescaled linear steps $\alpha_n=1/(1+(1-\gamma)n)$, single-state Q-learning with reward 1 has error exactly $e_0/(1+(1-\gamma)N)$ after $N$ updates.

*Solution.* $1-(1-\gamma)\alpha_n=\frac{1+(1-\gamma)(n-1)}{1+(1-\gamma)n}$, and the product over $n=1,\ldots,N$ telescopes to $1/(1+(1-\gamma)N)$.

**Exercise 28.7.** In the combination lock, a dithering agent advances with probability $p$ instead of $\frac12$. Generalize $E_n$.

*Solution.* $E_{k+1}=E_k+1+(1-p)E_{k+1}$ gives $E_{k+1}=(E_k+1)/p$, so $E_n=\sum_{j=1}^np^{-j}=\frac{p^{-n}-1}{1-p}$; for $p=\frac12$ this is $2^{n+1}-2$. With $\varepsilon$-greedy over $k$ actions and no information, $p=1/k$ and the time is of order $k^n$.

**Exercise 28.8.** Derive the max-norm Lipschitz constant of $U(Q)=Q+\alpha KD(T^\ast Q-Q)$ and the sufficient condition for a contraction.

*Solution.* Row $i$ of $U(Q)-U(Q')$ is $`(1-\alpha K_{ii}d_i)(Q_i-Q'_i)-\alpha\sum_{j\ne i}K_{ij}d_j(Q_j-Q'_j)+\alpha\sum_jK_{ij}d_j\big((T^\ast Q)_j-(T^\ast Q')_j\big)`$. Bound each term by the max norm, using $\Vert T^\ast Q-T^\ast Q'\Vert_\infty\le\gamma\Vert Q-Q'\Vert_\infty$. If $\alpha K_{ii}d_i\le1$ the sum of coefficients is $1-\alpha K_{ii}d_i+\alpha\sum_{j\ne i}\vert K_{ij}\vert d_j+\alpha\gamma\sum_j\vert K_{ij}\vert d_j$, which is below 1 iff $(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i$.

**Exercise 28.9.** Why does the HL-Gauss cross-entropy have a bounded gradient with respect to the logits, and what is the corresponding statement for the squared error?

*Solution.* $\partial/\partial\ell_i$ of $-\sum_jp_j\log q_j$ with $q=\mathrm{softmax}(\ell)$ is $q_i-p_i$; both are probability vectors, so $\Vert q-p\Vert_1\le2$. For $(\hat Q-y)^2$ the gradient with respect to the prediction is $2(\hat Q-y)$, unbounded in the error.

## Fundamentals and follow-up

### Q-learning and terminal states

**Fundamentals.** An action leads directly to a terminal state with reward 3. What is the one-step target if the episode ends at that transition?

**Follow-up.** A stored action value is 6, the next state has two possible action values 1 and 4, the reward is 2, the discount is $1/2$ and the learning rate is $1/4$. Find the Q-learning update.

### Worked solutions

**Fundamentals.** The target is 3 because a terminal state has zero continuation value in this episodic problem.

**Follow-up.** The nonterminal target is $2+(1/2)\max(1,4)=4$. The prediction error is target minus old value, $4-6=-2$. The updated estimate is $6+(1/4)(-2)=5.5$. Using the value of the next action actually taken would give a different target whenever that action has value 1.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Sutton and Barto, chapters 6, 7, and 11, cover SARSA, Q-learning, double learning, $n$-step methods, and the deadly triad. Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) surveys value-based deep RL; *Algorithms for Decision Making* ([B07](source:B07)) covers exploration and model-free methods. Primary sources: Watkins and Dayan, "Q-learning" (1992); Rummery and Niranjan (1994) for SARSA; van Hasselt (2010) for double Q-learning; Mnih et al., "Human-level control through deep reinforcement learning" (Nature, 2015); van Hasselt, Guez, and Silver (2016); Wang et al. (2016) for dueling networks; Schaul et al. (2016) for prioritized replay; Bellemare, Dabney, and Munos (2017) and Dabney et al. (2018) for distributional RL; Fortunato et al. (2018) for noisy networks; Hessel et al., "Rainbow" (2018); Horgan et al., "Ape-X" (2018); Kapturowski et al., "R2D2" (2019); Baird (1995) for the counterexample. Theory sections: Tsitsiklis, "Asynchronous stochastic approximation and Q-learning" (1994); Jaakkola, Jordan and Singh (1994); Singh, Jaakkola, Littman and Szepesvári (2000) for SARSA; Even-Dar and Mansour, "Learning rates for Q-learning" (2003); Li, Cai, Chen et al., "Is Q-learning minimax optimal? A tight sample complexity analysis" (2021, journal version 2024); Wainwright, "Variance-reduced Q-learning is minimax optimal" (2019); Kearns and Singh (2002) for E3; Brafman and Tennenholtz (2002) for R-max; Strehl et al. (2006) for delayed Q-learning; Achiam, Knight and Abbeel, "Towards characterizing divergence in deep Q-learning" (2019); Kumar et al., "Implicit under-parameterization inhibits data-efficient deep reinforcement learning" (2020); Munos (2007) and Munos and Szepesvári (2008) for fitted value iteration; Chen and Jiang, "Information-theoretic considerations in batch reinforcement learning" (2019); Imani and White (2018) for HL-Gauss; Farebrother et al., "Stop regressing" (2024); Schwarzer et al., "Bigger, better, faster" (2023); Obando-Ceron et al., "Mixtures of experts unlock parameter scaling for deep RL" (2024); Lee et al., "SimBa" (2024); Nauman et al., "Bigger, regularized, optimistic" (2024); Bhatt et al., "CrossQ" (2024); Gallici et al., "Simplifying deep temporal difference learning" (2024); Wang et al., "1000 layer networks for self-supervised RL" (2025).
