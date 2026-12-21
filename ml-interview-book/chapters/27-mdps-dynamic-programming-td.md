# Markov decision processes, dynamic programming, and temporal-difference learning

A delivery robot can take a short route that sometimes gets blocked, or a longer route that usually stays open. Taking a route affects where the robot will be and which options it will have next. Reinforcement learning studies decisions like these, where the consequences play out over a sequence of actions. We will first write down a model of that sequence and calculate how much a policy earns. Then we will see how to improve the policy and how to estimate its value from experience.

![The environment averages stochastic outcomes; the policy chooses among action values.](../diagrams/foundation-bellman.pdf)

## Markov decision processes

### The model

For the calculations below, assume finitely many states and actions and bounded rewards. A Markov decision process (MDP) is a tuple $(\mathcal{S},\mathcal{A},P,R,\gamma)$: states $\mathcal{S}$, actions $\mathcal{A}$, transition probabilities $P(s'\mid s,a)$, an expected immediate reward $R(s,a)$, and a discount factor $\gamma\in[0,1)$. At each step the agent observes $s_t$, chooses $a_t$, receives $r_{t+1}$, and moves to $s_{t+1}\sim P(\cdot\mid s_t,a_t)$. A policy $\pi(a\mid s)$ maps states to action distributions.

**The Markov property** requires that the next state and reward depend on the past only through the current state and action: $P(s_{t+1},r_{t+1}\mid s_t,a_t,s_{t-1},\ldots)=P(s_{t+1},r_{t+1}\mid s_t,a_t)$. Whether it holds depends on what we call the state. A single frame of a video game is not Markov if velocity matters (a ball's direction cannot be read from one frame), while a stack of recent frames may be. When the agent observes only partial information $o_t$ about a hidden state, the problem is a partially observable MDP (POMDP); the optimal agent then acts on its belief, the posterior over hidden states, or on a learned summary of history such as a recurrent state. Language-model generation is an MDP whose state is the prompt plus all tokens generated so far, which is Markov by construction.

**Reward versus return.** The reward is the immediate scalar signal; the return is the discounted sum of future rewards,

```math
G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\cdots=\sum_{k=0}^\infty\gamma^kr_{t+k+1}.
```

It satisfies the recursion $G_t=r_{t+1}+\gamma G_{t+1}$, the origin of every Bellman equation. Discounting keeps the infinite sum finite (bounded by $R_{\max}/(1-\gamma)$ for bounded rewards), expresses a preference for sooner rewards or a constant probability $1-\gamma$ of termination, and sets an effective horizon of about $1/(1-\gamma)$ steps: 100 for $\gamma=0.99$. Episodic tasks end at terminal states, after which all rewards are zero.

### Value functions

The state-value function of a policy is the expected return from a state,

```math
V^\pi(s)=\mathbb{E}_\pi[G_t\mid s_t=s],
```

and the action-value function starts by deliberately using action $a$ at state $s$, then follows $\pi$. This definition applies even if $\pi$ would never choose $a$ at $s$. We write the first-action experiment as

```math
Q^\pi(s,a)=\mathbb{E}[G_t\mid\text{start at }s,\ \text{take }a,\ \text{then follow }\pi].
```

They are related by $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ and $Q^\pi(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')$. The advantage $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ measures how much better an action is than the policy's average; it has zero mean under the policy, $\sum_a\pi(a\mid s)A^\pi(s,a)=0$.

### The Bellman expectation equation

Taking expectations of $G_t=r_{t+1}+\gamma G_{t+1}$ given $s_t=s$:

```math
V^\pi(s)=\sum_a\pi(a\mid s)\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big].
```

The value of a state is the expected immediate reward plus the discounted value of where you land. In vector form, with $r_\pi(s)=\sum_a\pi(a\mid s)R(s,a)$ and $P_\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a)$,

```math
v_\pi=r_\pi+\gamma P_\pi v_\pi\quad\Longrightarrow\quad v_\pi=(I-\gamma P_\pi)^{-1}r_\pi.
```

Here $I$ is the identity matrix and $P_\pi$ is the state transition matrix under the policy. Each row of $P_\pi$ sums to one and has nonnegative entries. Multiplying a vector by this matrix takes weighted averages, so it cannot make the largest absolute entry bigger.

That observation lets us justify the inverse. The product of stochastic matrices is stochastic, so every term $\gamma^kP_\pi^k$ has maximum absolute row sum $\gamma^k$. Because $0\le\gamma<1$, their series converges. Multiplying the partial sum by $I-\gamma P_\pi$ cancels consecutive terms and leaves $I-\gamma^{m+1}P_\pi^{m+1}$ after term $m$. The remainder goes to zero, proving the series is the inverse. Applying it to $r_\pi$ gives the discounted sum of expected rewards at each future step. A dense linear solve takes $O(|\mathcal S|^3)$ arithmetic with standard elimination. Large sparse transition matrices can make iteration more practical.

### The Bellman operator is a contraction

Define the policy backup $T^\pi$ by $(T^\pi v)(s)=r_\pi(s)+\gamma\sum_{s'}P_\pi(s,s')v(s')$. It takes a table of guesses $v$ and uses one-step reward and transition information to produce a new table. The value table $v_\pi$ is a fixed point, meaning that $T^\pi v_\pi=v_\pi$.

The maximum norm $\Vert x\Vert_\infty=\max_s|x(s)|$ measures the largest absolute entry of a table. For two starting tables $u$ and $v$, the rewards cancel when the backups are subtracted. The difference at state $s$ satisfies

```math
\begin{aligned}
|(T^\pi u)(s)-(T^\pi v)(s)|
&=\gamma\left|\sum_{s'}P_\pi(s,s')\big(u(s')-v(s')\big)\right|\\
&\le\gamma\sum_{s'}P_\pi(s,s')|u(s')-v(s')|\\
&\le\gamma\|u-v\|_\infty.
\end{aligned}
```

The last step uses the fact that the transition weights sum to one. Taking the maximum over $s$ gives the same bound on the two tables. If both were fixed points, this inequality would imply $\Vert u-v\Vert_\infty\le\gamma\Vert u-v\Vert_\infty$, which for $\gamma<1$ forces $u=v$. Starting from any $v_0$ and iterating $v_{k+1}=T^\pi v_k$, each step shrinks the error relative to the fixed point by a factor at most $\gamma$. After $k$ sweeps the error is at most $\gamma^k\Vert v_0-v_\pi\Vert_\infty$.

A practical stopping rule uses only tables already computed. If $\Vert v_{k+1}-v_k\Vert_\infty\le\epsilon$, then subsequent differences are at most $\gamma\epsilon,\gamma^2\epsilon,\ldots$. By the triangle inequality, the distance from $v_{k+1}$ to the limit is at most the sum of those differences, $\gamma\epsilon/(1-\gamma)$.

**Quick exercise.** One state has one action. It always stays in the same state and pays reward $2$. Use $\gamma=1/2$. Find the exact value and the first two updates from a zero guess.

**Solution.** The equation is $v=2+v/2$, so $v=4$. From zero the updates give $2$ and $3$. After the second update the observed change is $1$. The stopping bound gives $(1/2)\cdot1/(1-1/2)=1$, equal to the true error $4-3$ in this example.

### Policy improvement and optimality

Given $Q^\pi$, the greedy policy $\pi'(s)=\arg\max_aQ^\pi(s,a)$ is at least as good as $\pi$ everywhere.

**Policy improvement theorem.** If $Q^\pi(s,\pi'(s))\ge V^\pi(s)$ for all $s$, then $V^{\pi'}(s)\ge V^\pi(s)$ for all $s$.

*Proof.* Starting from $V^\pi(s)\le Q^\pi(s,\pi'(s))=\mathbb{E}[r_{t+1}+\gamma V^\pi(s_{t+1})\mid s_t=s,a_t=\pi'(s)]$, apply the hypothesis again to $V^\pi(s_{t+1})$, and repeat: $`V^\pi(s)\le\mathbb{E}_{\pi'}[r_{t+1}+\gamma r_{t+2}+\gamma^2V^\pi(s_{t+2})\mid s_t=s]\le\cdots\le V^{\pi'}(s)`$. $\square$

Acting greedily for one step and then following $\pi$ is no worse than following $\pi$ throughout, and inductively following the greedy policy forever is no worse either. If the greedy policy does not change, $\pi$ satisfies the Bellman optimality equation and is optimal:

```math
V^\ast(s)=\max_a\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\ast(s')\Big],\qquad Q^\ast(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q^\ast(s',a').
```

Every finite MDP has a deterministic optimal policy, greedy with respect to $Q^\ast$. The optimality operator $T^\ast$ (with the max) is also a $\gamma$-contraction in the max norm, using $|\max_af(a)-\max_ag(a)|\le\max_a|f(a)-g(a)|$, so it has a unique fixed point. Knowing $Q^\ast$ is enough to act optimally without a model, since $\arg\max_aQ^\ast(s,a)$ needs no transition probabilities, which is why Q-learning is model-free. Knowing only $V^\ast$ requires a one-step lookahead through the model.

Bellman's principle of optimality underlies this: an optimal policy's remaining decisions must be optimal for the state reached, whatever the earlier decisions were.

## Dynamic programming

Dynamic programming computes values and policies given a known model, using full expected backups over all successor states.

**Policy evaluation** iterates $v\leftarrow T^\pi v$. **Policy iteration** alternates full evaluation of the current policy with greedy improvement; since there are finitely many deterministic policies and each improvement strictly increases the value unless optimal, it terminates, typically in very few iterations. **Value iteration** applies the optimality operator directly, $v\leftarrow T^\ast v$, folding a single sweep of evaluation into each improvement. **Modified policy iteration** performs $m$ evaluation sweeps per improvement, interpolating between value iteration ($m=1$) and policy iteration ($m=\infty$). Asynchronous variants update states one at a time in any order, as long as every state keeps being updated; prioritized sweeping updates states whose values are changing most.

All of these instantiate **generalized policy iteration**: an evaluation process pulling the value function toward that of the current policy, and an improvement process making the policy greedy with respect to the current values, interacting until both stabilize at optimality. Nearly every RL algorithm, from SARSA to actor-critic and PPO, has this structure with sampled, approximate versions of both processes.

**Error after $k$ value-iteration steps.** Since $T^\ast$ contracts, $\Vert v_k-v^\ast\Vert_\infty\le\gamma^k\Vert v_0-v^\ast\Vert_\infty$, and the greedy policy with respect to $v_k$ has value within $\frac{2\gamma}{1-\gamma}\Vert v_k-v^\ast\Vert_\infty$ of optimal. Convergence slows as $\gamma\to1$, because rewards propagate backward only one step per sweep through the chain of states: a reward 100 steps away needs about 100 sweeps to influence the start state.

**Reward design.** In a continuing discounted task, adding $c$ to each reward shifts every value by $c/(1-\gamma)$ and preserves the optimal policy. With variable episode lengths, a positive per-step constant can favor longer episodes and a negative one can favor shorter ones. Positive reward scaling preserves policy preferences and changes the scale of learning targets. Potential-based shaping adds $\gamma\Phi(s')-\Phi(s)$ to each reward. The discounted shaping terms along a trajectory stopped after $T$ transitions sum to $-\Phi(s_0)+\gamma^T\Phi(s_T)$. The terminal term vanishes for bounded $\Phi$ in the infinite-horizon discounted case. In the stopped episodic case, setting $\Phi=0$ at all true terminal states gives the same policy-invariant shift. Otherwise, even a one-step episode can change its optimal action. With rewards 1 and 0, terminal potentials 0 and 2, initial potential 0 and $\gamma=0.9$, the shaped rewards are 1 and 1.8. [Grześ (2017)](https://kar.kent.ac.uk/60614/) develops the terminal-state case.

## Learning from experience: Monte Carlo methods

Without a model, values must be estimated from sampled experience. Monte Carlo (MC) prediction estimates $V^\pi(s)$ by averaging the returns observed after visits to $s$, using complete episodes generated by $\pi$:

```math
V(s)\leftarrow V(s)+\alpha\big(G_t-V(s)\big).
```

The return $G_t$ is an unbiased sample of $V^\pi(s_t)$, so with appropriate step sizes MC converges to $V^\pi$ by the law of large numbers. It needs no model and no Markov assumption on the state representation, since it never bootstraps from the values of other states. First-visit MC uses only the first visit to $s$ in each episode; every-visit MC uses all visits, which gives biased but consistent estimates and is simpler with function approximation.

Returns are computed backward through an episode in $O(T)$: $G_T=0$ (after the terminal step), $G_t=r_{t+1}+\gamma G_{t+1}$. Index conventions are a common source of off-by-one bugs: in code, `rewards[t]` is usually the reward received after taking `actions[t]` in `states[t]`, i.e. $r_{t+1}$.

**Variance.** $G_t$ sums many random rewards and depends on every subsequent action and transition, so its variance grows with the horizon. MC needs complete episodes and learns nothing until an episode ends, which is impractical for long or continuing tasks. Viewed as supervised learning, MC regresses $V(s_t)$ onto noisy targets $G_t$; with function approximation it minimizes the mean squared error to the returns, a well-defined regression problem.

## Temporal-difference learning

### TD(0)

Temporal-difference learning replaces the full return with a one-step bootstrapped target:

```math
\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t),\qquad V(s_t)\leftarrow V(s_t)+\alpha\thinspace \delta_t.
```

The TD error $\delta_t$ compares the current estimate with a one-step lookahead that uses the current estimate of the next state. At a terminal transition the target is just $r_{t+1}$, since the value of a terminal state is zero. Truncation is different from termination: when an episode is cut off by a time limit, the next state is not terminal, and the target must still bootstrap from $V(s_{t+1})$; treating a time-limit cut as termination teaches the agent that the world ends at the time limit, biasing values downward (Pardo et al., 2018). Gymnasium separates `terminated` from `truncated` for this reason.

**Why a biased target converges.** The target $r_{t+1}+\gamma V(s_{t+1})$ is biased whenever $V$ is wrong, but its expectation is $(T^\pi V)(s_t)$, so in expectation TD performs a stochastic, sampled version of the Bellman operator. For tabular values with step sizes satisfying the Robbins-Monro conditions, TD(0) converges to $V^\pi$ with probability 1. The bias shrinks as $V$ improves.

**TD versus MC.** TD learns online from incomplete episodes, updating after every step, so it can learn before rewards arrive and works for continuing tasks. Its targets have lower variance, since they depend on only one random reward and transition, at the cost of bias from bootstrapping. On a fixed batch of experience, batch TD converges to the value function of the maximum-likelihood Markov model of the data (the certainty-equivalence estimate), while batch MC converges to the values that minimize squared error on observed returns; TD exploits the Markov structure and generalizes better when the state is Markov, while MC is more robust when it is not. Bootstrapping propagates errors from aliased or non-Markov state representations, since the target relies on the value estimate of a state that may conflate different situations.

### $n$-step returns

The $n$-step return interpolates between TD(0) and MC:

```math
G_t^{(n)}=r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^{n-1}r_{t+n}+\gamma^nV(s_{t+n}).
```

$n=1$ is TD(0); $n=\infty$ (to the end of the episode) is MC. Larger $n$ reduces bias and propagates rewards faster (a reward reaches states $n$ steps back in one update) at the cost of higher variance and of delaying updates by $n$ steps; the best $n$ is usually intermediate. Implementations keep a circular buffer of the last $n$ transitions and handle episode ends by truncating the sum at termination.

### TD($\lambda$) and eligibility traces

The $\lambda$-return averages all $n$-step returns with geometrically decaying weights:

```math
G_t^\lambda=(1-\lambda)\sum_{n=1}^\infty\lambda^{n-1}G_t^{(n)},
```

with weights summing to one. In an episode ending at $T$, all returns with $n\ge T-t$ equal the MC return, which receives the remaining weight $\lambda^{T-t-1}$. $\lambda=0$ gives TD(0) and $\lambda=1$ gives MC. This forward view requires future rewards. The backward view implements it online with an eligibility trace $e(s)$ per state, which records how recently and frequently each state was visited:

```math
e_t(s)=\gamma\lambda\thinspace e_{t-1}(s)+\mathbf 1[s=s_t],\qquad V(s)\leftarrow V(s)+\alpha\thinspace \delta_t\thinspace e_t(s)\ \ \text{for all }s.
```

Each TD error is broadcast to recently visited states in proportion to their eligibility: when an unexpected reward arrives, credit flows back to the states that led to it, decaying with time. For offline updates over complete episodes, the backward and forward views are equivalent; true online TD($\lambda$) makes them equivalent online as well. With function approximation the trace becomes a vector over parameters, $e_t=\gamma\lambda e_{t-1}+\nabla_\theta V_\theta(s_t)$.

### Semi-gradient TD with function approximation

With a parameterized value function $V_\theta$, TD updates $\theta\leftarrow\theta+\alpha\thinspace \delta_t\thinspace \nabla_\theta V_\theta(s_t)$, treating the target $r_{t+1}+\gamma V_\theta(s_{t+1})$ as a constant. This is a semi-gradient: it ignores the target's dependence on $\theta$. It is not the gradient of any fixed objective. For a fixed state $s$, write $U=r+\gamma V_\theta(s')$ for the random one-step target and $m_\theta(s)=\mathbb E[U\mid s]$ for its Bellman expectation. The squared Bellman error at $s$ is $(m_\theta(s)-V_\theta(s))^2$. Its gradient is twice

```math
(m_\theta(s)-V_\theta(s))(\nabla_\theta m_\theta(s)-\nabla_\theta V_\theta(s)).
```

The two factors are expectations over the reward and next state. Multiplying two estimates from independent transitions out of the same state gives an unbiased estimate of their product. Using the same transition in both factors generally adds a covariance term. In particular, differentiating the sample loss $(U-V_\theta(s))^2$ estimates the gradient of an objective that adds $\mathop{\mathrm{Var}}\nolimits (U\mid s)$ to the squared Bellman error. This is the double-sampling problem. Semi-gradient TD with linear function approximation converges on-policy to the TD fixed point, whose error is within a factor $\frac{1}{1-\gamma}$ of the best achievable in the representation (Tsitsiklis and Van Roy, 1997); off-policy, or with nonlinear approximators, it can diverge (the deadly triad, Chapter 28). Modern deep RL trains critics by regressing $V_\theta(s)$ onto stop-gradient targets such as $n$-step or $\lambda$-returns, which is semi-gradient TD in supervised form.

### Generalized advantage estimation

Policy-gradient methods need advantage estimates (Chapter 29). With TD errors $\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)$, the $n$-step advantage estimate is $\hat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}$, because the intermediate value terms telescope: $\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}=-V(s_t)+r_{t+1}+\cdots+\gamma^{n-1}r_{t+n}+\gamma^nV(s_{t+n})$. Generalized advantage estimation (GAE; Schulman et al., 2016) takes the $\lambda$-weighted average:

```math
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^\infty(\gamma\lambda)^l\delta_{t+l},
```

For a stored rollout, define two flags for the transition out of $s_t$. Let $d_t=1$ if the task really terminates. Let $c_t=1$ if the next entry in the array continues the same episode. These answer different questions: whether the next state has future value and whether we should keep adding TD errors from later array entries. Use

```math
\delta_t=r_{t+1}+\gamma(1-d_t)V(s_{t+1})-V(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
```

At a true terminal state, both the bootstrap and the trace stop. If a time limit interrupts a continuing task, use the value of the last observation **before** the reset for the bootstrap, but stop the trace before the next episode. If the time limit is part of the task’s objective, treat it as termination and include the remaining time in the state when needed. [Farama’s explanation of termination and truncation](https://farama.org/Gymnasium-Terminated-Truncated-Step-API).

**Practice.** Take $\gamma=0.9$, $\lambda=0.8$, integer rewards $(1,10)$, current values $(2,0)$ and next values $(4,100)$. The first transition ends a rollout by truncation, and the second belongs to a new episode that truly terminates. The first TD error is $1+0.9\cdot4-2=2.6$ and the second is 10. The advantages are $(2.6,10)$ because the trace cannot connect those episodes.

With $\lambda=0$, the advantage is the one-step TD error. With $\lambda=1$ the value terms telescope until the boundary. This gives the Monte Carlo advantage for a complete episode, or a return with a value estimate at the end of a truncated rollout. The target for the value prediction at $t$ is $\hat A_t+V(s_t)$.

### On-policy and off-policy prediction

Everything above estimates the value of the policy that generated the data (on-policy). To estimate the value of a target policy $\pi$ from data generated by a behaviour policy $\mu$, returns are reweighted by importance ratios $\rho_t=\pi(a_t\mid s_t)/\mu(a_t\mid s_t)$; the weight of an $n$-step return is the product of $n$ ratios, whose variance can explode with the horizon (Chapter 3). Truncated ratios (Retrace, V-trace) trade bias for variance. Q-learning avoids importance sampling for one-step targets by bootstrapping with the target policy's greedy action directly, which is why experience replay is naturally compatible with it (Chapter 28).

## Mechanisms in depth: lemmas used everywhere else in RL

The Bellman equations above are the vocabulary of reinforcement learning. A few further results do most of the work in proofs and in interview arguments: an exact formula for the difference between two policies' values, a bound on how model errors become value errors, the fixed point that linear TD actually converges to, and the reason that fixed point can fail to exist off-policy. This section derives each and checks it on small examples.

### A worked two-state evaluation

Let a fixed policy induce transitions $`P_\pi=\begin{pmatrix}0.9&0.1\cr 0.2&0.8\end{pmatrix}`$, rewards $r_\pi=(1,0)$ and $\gamma=0.9$. Then

```math
I-\gamma P_\pi=\begin{pmatrix}0.19&-0.09\\-0.18&0.28\end{pmatrix},\qquad
\det=0.0370,\qquad
v_\pi=\frac{1}{0.037}\begin{pmatrix}0.28\\0.18\end{pmatrix}\approx\begin{pmatrix}7.57\\4.86\end{pmatrix}.
```

Two sanity checks are worth saying aloud. Both values lie between $0$ and $R_{\max}/(1-\gamma)=10$. State 2 earns nothing directly but reaches state 1 often enough to be worth about 4.86. Iterative evaluation from $v_0=0$ reduces the max-norm error by at least a factor $0.9$ per sweep, so reaching an error of $10^{-3}$ from an initial error of about $7.6$ needs at most $\lceil\log(7.6\times10^3)/\log(1/0.9)\rceil=85$ sweeps; the observed number is usually smaller, because the contraction factor is a worst-case bound.

### The performance-difference lemma

Define the normalized discounted state-occupancy of a policy started at $s_0$, $d^\pi(s)=(1-\gamma)\sum_t\gamma^tP(s_t=s\mid s_0,\pi)$. For any two policies,

```math
V^{\pi'}(s_0)-V^\pi(s_0)=\frac{1}{1-\gamma}\thinspace\mathbb E_{s\sim d^{\pi'}}\thinspace\mathbb E_{a\sim\pi'(\cdot\mid s)}\big[A^\pi(s,a)\big].
```

*Proof.* Along a trajectory generated by $\pi'$, write $V^{\pi'}(s_0)=\mathbb E_{\pi'}[\sum_t\gamma^tr_{t+1}]$ and add the telescoping sum $\sum_t\gamma^t(\gamma V^\pi(s_{t+1})-V^\pi(s_t))=-V^\pi(s_0)$, valid for bounded values. This gives $V^{\pi'}(s_0)-V^\pi(s_0)=\mathbb E_{\pi'}[\sum_t\gamma^t(r_{t+1}+\gamma V^\pi(s_{t+1})-V^\pi(s_t))]$. Conditioning on $(s_t,a_t)$, the bracket has expectation $A^\pi(s_t,a_t)$, and collecting the discounted visitation weights gives the occupancy form. $\square$

The lemma says that a new policy is better exactly when, *on the states it will itself visit*, it chooses actions with positive advantage under the old policy. That last clause is the difficulty of policy optimization: the advantage is estimated on states visited by $\pi$, while the lemma weights states by $d^{\pi'}$. Conservative policy iteration, TRPO and PPO replace $d^{\pi'}$ by $d^\pi$ and control the error by keeping $\pi'$ close to $\pi$ (Chapter 29). The policy improvement theorem is the special case where the greedy policy has nonnegative advantage in every state, so the expectation is nonnegative whatever the occupancy.

### The simulation lemma: how model error becomes value error

Model-based RL plans in an estimated model $\hat P$. Suppose rewards are known and $\Vert\hat P(\cdot\mid s,a)-P(\cdot\mid s,a)\Vert_1\le\epsilon$ for every state-action pair. Subtracting the two Bellman equations for a fixed policy gives $v-\hat v=\gamma P_\pi v-\gamma\hat P_\pi\hat v$, and rearranging,

```math
v-\hat v=\gamma(I-\gamma\hat P_\pi)^{-1}(P_\pi-\hat P_\pi)v.
```

The inverse has max-norm at most $1/(1-\gamma)$, each row of $(P_\pi-\hat P_\pi)v$ is bounded by $\epsilon\Vert v\Vert_\infty$ by Hölder's inequality, and $\Vert v\Vert_\infty\le R_{\max}/(1-\gamma)$. Therefore

```math
\Vert v-\hat v\Vert_\infty\le\frac{\gamma\epsilon R_{\max}}{(1-\gamma)^2}.
```

The two factors of $1/(1-\gamma)$ have distinct meanings: one is the size of the values being mispredicted, the other the number of steps over which one-step errors compound. With $\gamma=0.99$, a one-step transition error of 1 percent in total variation can permit value errors comparable to the entire value range. This is the quantitative reason that long-horizon planning in a learned model is fragile, that model-based methods use short rollouts or ensembles (Chapter 30), and that a planner can exploit model errors by steering toward states where the model is optimistic.

### Linear TD converges to a projected fixed point

With features $\phi(s)\in\mathbb R^k$ stacked in a matrix $\Phi$, semi-gradient TD(0) under a state distribution $D=\mathrm{diag}(d)$ has expected update $\theta\leftarrow\theta+\alpha(b-A\theta)$, where

```math
A=\Phi^\top D(I-\gamma P_\pi)\Phi,\qquad b=\Phi^\top Dr_\pi.
```

Its fixed point $\theta_{\mathrm{TD}}=A^{-1}b$ is not the least-squares fit of $v_\pi$. It satisfies the *projected Bellman equation* $\Phi\theta=\Pi_D T^\pi\Phi\theta$, where $\Pi_D$ projects onto the span of the features in the $D$-weighted norm: apply the Bellman operator, which generally leaves the representable subspace, then project back.

When $d$ is the stationary distribution of $P_\pi$, the transition matrix is a non-expansion in the $D$-norm. By Jensen's inequality and stationarity,

```math
\Vert P_\pi x\Vert_D^2=\sum_sd(s)\Big(\sum_{s'}P_\pi(s,s')x(s')\Big)^2\le\sum_sd(s)\sum_{s'}P_\pi(s,s')x(s')^2=\sum_{s'}d(s')x(s')^2.
```

Projection is also a non-expansion in that norm, so $\Pi_DT^\pi$ is a $\gamma$-contraction and the fixed point exists and is unique. The same inequality shows that $x^\top A x>0$ for nonzero $x=\Phi\theta$ when the features are linearly independent, which makes the expected update stable. The error bound follows from Pythagoras in the $D$-norm. Since $\Pi_Dv_\pi-\Phi\theta_{\mathrm{TD}}=\Pi_DT^\pi v_\pi-\Pi_DT^\pi\Phi\theta_{\mathrm{TD}}$ has norm at most $\gamma\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D$,

```math
\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D^2=\Vert v_\pi-\Pi_Dv_\pi\Vert_D^2+\Vert\Pi_Dv_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D^2
\le\Vert v_\pi-\Pi_Dv_\pi\Vert_D^2+\gamma^2\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D^2,
```

so $\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D\le(1-\gamma^2)^{-1/2}\Vert v_\pi-\Pi_Dv_\pi\Vert_D$. This is the constant of Tsitsiklis and Van Roy (1997), slightly sharper than $1/(1-\gamma)$. With $\gamma=0.99$, TD's error may still be about seven times the best representable error. TD trades this approximation penalty for lower variance than Monte Carlo regression.

### A two-state off-policy divergence

Take two states with scalar features $\phi_1=1$ and $\phi_2=2$, so $V_\theta=(\theta,2\theta)$. State 1 transitions to state 2 with reward zero, and state 2 transitions to itself with reward zero, so the true values are zero and $\theta=0$ is representable. If updates are made only on the transition from state 1, as happens when an off-policy behaviour distribution visits state 1 but the target policy's continuation from state 2 is never sampled, the expected update is

```math
\theta\leftarrow\theta+\alpha\big(0+\gamma\cdot2\theta-\theta\big)\cdot1=\big(1+\alpha(2\gamma-1)\big)\theta,
```

which grows without bound for every $\gamma>1/2$ and every positive step size. In matrix form $A=1-2\gamma<0$. Under the on-policy stationary distribution, all mass eventually sits on state 2 and $A=2(2-2\gamma)>0$. The representation, the bootstrapped target and the distribution mismatch are each harmless alone; together they diverge. This is the "deadly triad" of Chapter 28 in its smallest form. Gradient-TD methods (GTD2, TDC) and emphatic TD restore convergence by optimizing the projected Bellman error or reweighting the distribution.

### Batch TD and batch Monte Carlo disagree on the same data

Consider eight logged episodes: one is $A\to B$ with zero reward on both steps, six are a single step from $B$ with reward 1, and one is a single step from $B$ with reward 0 (Sutton and Barto's example; undiscounted). Batch Monte Carlo averages the observed returns from each state: $V(B)=6/8=0.75$, and $V(A)=0$ because the only return observed from $A$ was zero. Batch TD converges to the value of the maximum-likelihood Markov model: $A$ always moves to $B$ with reward zero, so $V(A)=V(B)=0.75$.

Which answer is better depends on whether the Markov assumption holds. If the process really is Markov, the TD answer uses all eight episodes to estimate what happens after reaching $B$, and it predicts future returns from $A$ better. If arriving through $A$ changes what happens in $B$ (the state is aliased), the Monte Carlo answer is unbiased and TD propagates a wrong value. Interviewers use this example to test whether a candidate can explain bootstrapping as an assumption about the state rather than as a numerical trick.

### Planning as a linear program

The optimal value function is the smallest $v$ satisfying $v(s)\ge R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v(s')$ for all $s,a$, so it solves the linear program

```math
\min_v\sum_s\mu_0(s)v(s)\quad\text{subject to}\quad v\ge R_a+\gamma P_av\ \text{for all }a,
```

for any initial distribution $\mu_0$ with full support. The dual variables are discounted state-action occupancies $x(s,a)\ge0$ satisfying the flow constraints $\sum_ax(s',a)=\mu_0(s')+\gamma\sum_{s,a}P(s'\mid s,a)x(s,a)$, with objective $\sum_{s,a}x(s,a)R(s,a)$. Each feasible $x$ corresponds to a stationary policy $\pi(a\mid s)\propto x(s,a)$. The dual view makes constraints on behaviour linear: a limit on the expected discounted cost of a safety-relevant action becomes one more linear inequality on $x$, which is the basis of constrained MDPs. It also explains why stochastic policies can be optimal under such constraints even though unconstrained finite MDPs always have a deterministic optimum: the optimum of a linear program lies at a vertex, and an added constraint can create vertices that mix actions.

### A worked debugging question

A candidate's critic for a robot task predicts values near $-30$ at all states, while the observed discounted returns are near $-5$. The interviewer asks what to check. Start with the target: a value of $-30$ with per-step rewards near $-0.3$ and $\gamma=0.99$ is the infinite-horizon value $-0.3/(1-0.99)$, which suggests that episode terminations are not zeroing the bootstrap, or that time-limit truncations are being treated inconsistently. Next check the indexing of rewards, since an off-by-one shift pairs each state with the wrong reward. Then compare the critic with Monte Carlo returns on held-out episodes from the current policy; if the error is concentrated in states the current policy rarely visits, the data distribution rather than the target is the likely cause. Finally, if the critic is trained from replay data of older policies, test whether the error grows with the age of the data, which indicates off-policy bias rather than an implementation bug.

### Executable MDP checks

```python
# MDP derivation checks: evaluation, performance difference, simulation lemma, TD fixed point.
def mdp_derivation_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    P = np.array([[.9, .1], [.2, .8]]); r = np.array([1., 0.]); g = .9
    v = np.linalg.solve(np.eye(2) - g * P, r)
    assert np.allclose(v, np.array([.28, .18]) / .037)
    # Performance-difference lemma on a random MDP with stochastic policies.
    S, A = 4, 3
    T = rng.dirichlet(np.ones(S), size=(S, A)); R = rng.uniform(size=(S, A))
    def evaluate(pi):
        Ppi = np.einsum('sa,sat->st', pi, T); rpi = (pi * R).sum(1)
        V = np.linalg.solve(np.eye(S) - g * Ppi, rpi)
        return V, R + g * T @ V, Ppi
    pi, pi2 = rng.dirichlet(np.ones(A), S), rng.dirichlet(np.ones(A), S)
    V1, Q1, _ = evaluate(pi); V2, _, P2 = evaluate(pi2)
    s0 = np.eye(S)[0]
    d2 = (1 - g) * s0 @ np.linalg.inv(np.eye(S) - g * P2)
    advantage = ((Q1 - V1[:, None]) * pi2).sum(1)
    assert np.isclose(V2[0] - V1[0], d2 @ advantage / (1 - g))
    # Simulation lemma bound.
    That = 0.95 * T + 0.05 * rng.dirichlet(np.ones(S), size=(S, A))
    eps = np.abs(That - T).sum(-1).max()
    Phat = np.einsum('sa,sat->st', pi, That)
    vhat = np.linalg.solve(np.eye(S) - g * Phat, (pi * R).sum(1))
    assert np.abs(V1 - vhat).max() <= g * eps * R.max() / (1 - g)**2
    # Linear TD fixed point and the (1 - g^2)^(-1/2) bound under the stationary distribution.
    Ppi = np.einsum('sa,sat->st', pi, T); rpi = (pi * R).sum(1)
    w, vecs = np.linalg.eig(Ppi.T); d = np.real(vecs[:, np.argmin(abs(w - 1))]); d /= d.sum()
    D = np.diag(d); Phi = rng.normal(size=(S, 2))
    Amat = Phi.T @ D @ (np.eye(S) - g * Ppi) @ Phi; theta = np.linalg.solve(Amat, Phi.T @ D @ rpi)
    norm = lambda x: np.sqrt(x @ D @ x)
    proj = Phi @ np.linalg.solve(Phi.T @ D @ Phi, Phi.T @ D @ V1)
    assert norm(V1 - Phi @ theta) <= norm(V1 - proj) / np.sqrt(1 - g**2) + 1e-12
    assert np.all(np.linalg.eigvals(Amat + Amat.T) > 0)
    # Off-policy divergence: A = 1 - 2 gamma < 0 for gamma > 1/2.
    theta_off = 1.
    for _ in range(100): theta_off *= 1 + .1 * (2 * g - 1)   # 1.08^100
    assert theta_off > 1000
    print('MDP: v_pi', v, 'PDL gap', V2[0] - V1[0], 'TD error / projection error',
          norm(V1 - Phi @ theta) / norm(V1 - proj), 'off-policy theta', theta_off)
mdp_derivation_checks()
```

The random-MDP checks test the identities on one instance each; the proofs above are what establish them in general.

## Theory in depth: optimality, complexity and stochastic approximation

The earlier sections state several results that an expert is expected to prove on a whiteboard: that an optimal deterministic policy exists, that acting greedily on an approximate value function costs a bounded amount, that TD converges and how fast, and why some off-policy methods converge where TD does not. This section proves them or, where a full proof is long, states them with their assumptions and a labelled proof sketch. Each subsection ends with a laboratory that tests its claim on a small example; the laboratories use their own seeded generators and names prefixed `t27_`, so they do not change the numbers printed by the laboratories further on.

### Deterministic optimal policies exist, and greedy policies lose at most $2\gamma\varepsilon/(1-\gamma)$

Two facts about the Bellman operators do most of the work. Both $T^\pi$ and $T^\ast$ are **monotone**: if $u\le v$ componentwise then $T^\pi u\le T^\pi v$ and $T^\ast u\le T^\ast v$, because they add rewards to nonnegative combinations of the input. And for every stationary policy, $T^\pi v\le T^\ast v$, since a maximum over actions is at least any average of them.

**Theorem (existence).** In a finite discounted MDP, let $v^\ast$ be the unique fixed point of $T^\ast$ and let $\pi^\ast$ be any deterministic policy greedy with respect to it, $\pi^\ast(s)\in\arg\max_a[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v^\ast(s')]$. Then $v_{\pi^\ast}=v^\ast\ge v_\pi$ for every stationary policy $\pi$.

*Proof.* Greediness means $T^{\pi^\ast}v^\ast=T^\ast v^\ast=v^\ast$, so $v^\ast$ is a fixed point of $T^{\pi^\ast}$, whose unique fixed point is $v_{\pi^\ast}$; hence $v_{\pi^\ast}=v^\ast$. For any stationary $\pi$, $T^\pi v^\ast\le T^\ast v^\ast=v^\ast$; applying the monotone $T^\pi$ repeatedly gives $(T^\pi)^kv^\ast\le v^\ast$ for all $k$, and the left side converges to $v_\pi$. $\square$

The same $v^\ast$ bounds policies that use the entire past. At any time, condition on the history up through the current state $S_t$. For each possible action, the one-step reward plus $\gamma v^\ast(S_{t+1})$ has conditional expectation at most $v^\ast(S_t)$ by the maximizing Bellman equation. Averaging over the action preserves the inequality. Multiply the inequality at time $t$ by $\gamma^t$ and sum in expectation for $t=0,\ldots,T-1$. The adjacent value terms cancel, leaving

```math
\mathbb E\left[\sum_{t=0}^{T-1}\gamma^t R_{t+1}+\gamma^T v^\ast(S_T)\ \middle|\ S_0=s\right]\le v^\ast(s).
```

Because $v^\ast$ is bounded and $\gamma<1$, the final term vanishes as $T$ grows. The greedy stationary policy already achieves $v^\ast$, so neither extra history nor action randomization increases value in this fully observable, unconstrained discounted problem.

**Theorem (greedy-policy loss).** If $\Vert v-v^\ast\Vert_\infty\le\varepsilon$ and $\pi$ is greedy with respect to $v$, then $\Vert v^\ast-v_\pi\Vert_\infty\le2\gamma\varepsilon/(1-\gamma)$.

*Proof.* Greediness gives $T^\pi v=T^\ast v$. Then

```math
v^\ast-v_\pi=(T^\ast v^\ast-T^\ast v)+(T^\pi v-T^\pi v_\pi),
```

and the two contractions give $\Vert v^\ast-v_\pi\Vert_\infty\le\gamma\varepsilon+\gamma\Vert v-v_\pi\Vert_\infty\le\gamma\varepsilon+\gamma(\varepsilon+\Vert v^\ast-v_\pi\Vert_\infty)$. Solving for $\Vert v^\ast-v_\pi\Vert_\infty$ gives the bound. $\square$

The bound is attained, so it cannot be improved in general. Let state 0 have two actions, "stay" (reward 0, remain in state 0) and "go" (reward 0, move to an absorbing state 1 that pays $b$ per step). Then $v^\ast=(\gamma b/(1-\gamma),\thinspace b/(1-\gamma))$. Perturb it to $v=v^\ast+(\varepsilon,-\varepsilon)$. The greedy comparison at state 0 is $\gamma v(0)$ against $\gamma v(1)$, and "stay" wins whenever $2\gamma\varepsilon>\gamma b$. With $b$ just below $2\varepsilon$, the greedy policy stays forever, earns zero, and loses $\gamma b/(1-\gamma)\approx2\gamma\varepsilon/(1-\gamma)$. The factor $1/(1-\gamma)$ is the price of a per-step mistake repeated over the effective horizon; the factor 2 comes from an error that inflates one action and deflates another.

### Policy iteration is Newton's method

Write the optimality equation as a root-finding problem, $F(v)=T^\ast v-v=0$. $F$ is piecewise linear: on the region of value functions for which a policy $\pi$ is greedy, $F(v)=r_\pi+(\gamma P_\pi-I)v$, with Jacobian $\gamma P_\pi-I$. A Newton step from $v_k$ with $\pi_{k+1}$ greedy for $v_k$ is therefore

```math
v_{k+1}=v_k-(\gamma P_{\pi_{k+1}}-I)^{-1}\big(r_{\pi_{k+1}}+\gamma P_{\pi_{k+1}}v_k-v_k\big)=(I-\gamma P_{\pi_{k+1}})^{-1}r_{\pi_{k+1}}=v_{\pi_{k+1}},
```

which is exactly one step of policy iteration: greedy improvement followed by exact evaluation (Puterman and Brumelle, 1979). The Newton view explains the observed behaviour. Value iteration is a fixed-point iteration that contracts the error by $\gamma$ per sweep; policy iteration converges superlinearly near the solution and, because $F$ has finitely many linear pieces, terminates exactly once the greedy policy stops changing. Each step costs a linear solve, $O(\vert S\vert^3)$ directly, against $O(\vert S\vert^2\vert A\vert)$ for a sweep of value iteration.

**Complexity.** How many iterations does policy iteration need? Ye (2011) proved that for a fixed discount factor the simplex method with Dantzig's rule and Howard's policy iteration are *strongly polynomial*: the number of iterations is bounded by a polynomial in the numbers of states and actions, independent of the reward values. Hansen, Miltersen and Zwick (2013) and Scherrer (2016) sharpened the bound to order $m/(1-\gamma)$ times a logarithmic factor, where $m$ is the number of state–action pairs. The dependence on $1/(1-\gamma)$ matters: when the discount is allowed to approach 1 with the problem size, families of MDPs are known on which policy iteration takes exponentially many iterations (Hollanders, Delvenne and Jungers, 2012). Value iteration is not strongly polynomial even for fixed $\gamma$: the number of sweeps needed to identify an optimal policy can grow without bound with the rewards' values (Feinberg and Huang, 2014), because two actions whose values differ by a tiny amount are separated only when the error falls below that difference. These results are cited from the papers' statements, not re-derived here.

The laboratory builds a random MDP with 300 states, 3 actions, $\gamma=0.99$ and sparse transitions. Starting from $v=0$, policy iteration's errors are $1.3$, then $0.038$, then $0$ to machine precision: it reaches the optimal policy after three improvements, and each step is checked to equal the Newton update. After the same three sweeps, value iteration's error is still about 72. The second check perturbs $v^\ast$ randomly 60 times; the worst ratio of the greedy policy's loss to the bound $2\gamma\varepsilon/(1-\gamma)$ is $0.040$, far from the worst case, while the two-state construction above attains the bound with ratio $1.000000$.

```python
# Optimality, policy iteration as Newton's method, and the greedy-policy loss bound.
import numpy as np
def t27_optimality_checks():
    r = np.random.default_rng(2701)
    S, A, g = 300, 3, 0.99
    P = r.dirichlet(np.ones(S) * 0.02, size=(S, A)); R = r.uniform(size=(S, A))
    def evaluate(pi):                                   # deterministic policy pi[s]
        Pp = P[np.arange(S), pi]; return np.linalg.solve(np.eye(S) - g * Pp, R[np.arange(S), pi])
    Tstar = lambda v: (R + g * P @ v).max(1)
    pi = np.zeros(S, int)                               # exact v* by policy iteration run to termination
    while True:
        vstar = evaluate(pi); new = (R + g * P @ vstar).argmax(1)
        if (new == pi).all(): break
        pi = new
    # Policy iteration from a poor start, recording the error after each step: it equals Newton's method on F(v) = T*v - v.
    v_k = np.zeros(S); errs = []
    for k in range(10):
        pi = (R + g * P @ v_k).argmax(1)
        Pp = P[np.arange(S), pi]
        newton = v_k - np.linalg.solve(g * Pp - np.eye(S), Tstar(v_k) - v_k)   # Newton step with Jacobian g P_pi - I
        v_next = evaluate(pi)
        assert np.allclose(newton, v_next)
        errs.append(np.abs(v_next - vstar).max()); v_k = v_next
        if errs[-1] < 1e-12: break
    vi_err, u = [], np.zeros(S)
    for k in range(len(errs)): u = Tstar(u); vi_err.append(np.abs(u - vstar).max())
    # Greedy-policy loss: for v with ||v - v*|| = eps, the greedy policy loses at most 2 g eps / (1 - g).
    worst = 0.0
    for trial in range(60):
        eps = 10 ** r.uniform(-3, 0.5); vv = vstar + eps * r.uniform(-1, 1, S)
        e = np.abs(vv - vstar).max(); pi = (R + g * P @ vv).argmax(1)
        loss = np.abs(vstar - evaluate(pi)).max(); worst = max(worst, loss / (2 * g * e / (1 - g)))
    # A two-state MDP on which the bound is attained: state 0 can stay (reward 0) or go to the absorbing
    # state 1 (reward b per step there). Perturbing v* by +eps at state 0 and -eps at state 1 makes "stay" greedy.
    e2 = 0.1; b = 2 * e2 * (1 - 1e-9); vs = np.array([g * b / (1 - g), b / (1 - g)])
    vv = vs + np.array([e2, -e2]); stay, go = g * vv[0], g * vv[1]
    tight = (vs[0] - 0.0) / (2 * g * e2 / (1 - g)) if stay > go else None
    return errs, vi_err, worst, tight
t27_errs, t27_vi_err, t27_worst, t27_tight = t27_optimality_checks()
print("policy iteration (= Newton) max errors:", ["%.1e" % e for e in t27_errs])
print("value iteration errors after as many sweeps:", ["%.1e" % e for e in t27_vi_err])
print("largest observed loss / bound 2*gamma*eps/(1-gamma): %.3f" % t27_worst)
print("two-state example: loss / bound = %.6f" % t27_tight)
assert t27_worst <= 1 + 1e-9 and t27_tight is not None and t27_tight > 0.999
```

### Finite horizons, average reward and Blackwell optimality

Discounting is one of three standard criteria, and interviews for operations, robotics and RLHF roles probe the other two.

**Finite horizon.** With horizon $H$ and no discount, the value depends on the number of steps remaining, $V_h(s)=\max_a[R(s,a)+\sum_{s'}P(s'\mid s,a)V_{h+1}(s')]$ with $V_H=0$, computed by backward induction in $H$ sweeps. The optimal policy is generally *non-stationary*: near the end of the horizon it takes actions that pay immediately and ignores their long-run cost. Episodic RL for language models, where a response has a maximum length, is of this kind, although implementations usually use one stationary policy and let the state (the tokens so far) carry the position.

**Average reward.** For continuing tasks without a natural discount, the criterion is the *gain* $g_\pi=\lim_{T\to\infty}\frac1T\mathbb E_\pi[\sum_{t< T}r_{t+1}]$. In a *unichain* MDP (every stationary policy induces a single recurrent class), the gain is the same from every state, $g_\pi=d_\pi^\top r_\pi$ with $d_\pi$ the stationary distribution, and the *bias* $h_\pi$, the expected total excess of reward over the gain, satisfies the Poisson equation

```math
g_\pi\mathbf 1+h_\pi=r_\pi+P_\pi h_\pi,\qquad d_\pi^\top h_\pi=0.
```

The optimality equation is $g^\ast+h(s)=\max_a[R(s,a)+\sum_{s'}P(s'\mid s,a)h(s')]$. It is not a contraction (there is no $\gamma$), but *relative value iteration*, $v\leftarrow T v-(Tv)(s_0)\mathbf 1$ with the undiscounted operator $T$, converges for aperiodic unichain MDPs, and the subtracted constant converges to $g^\ast$. The TD analogue, differential TD, uses $\delta_t=r_{t+1}-\bar g+V(s_{t+1})-V(s_t)$ and updates the gain estimate $\bar g$ with the same TD error (Wan, Naik and Sutton, 2021).

**The Laurent expansion.** The two criteria are linked as $\gamma\to1$. Write $P^\ast_\pi=\lim_T\frac1T\sum_{t< T}P_\pi^t$ (for a unichain policy, every row equals $d_\pi^\top$) and split $\sum_t\gamma^tP_\pi^t=\sum_t\gamma^tP^\ast_\pi+\sum_t\gamma^t(P_\pi^t-P^\ast_\pi)$. The first sum is $P^\ast_\pi/(1-\gamma)$; the second converges as $\gamma\to1$ to the deviation matrix $H_\pi=(I-P_\pi+P^\ast_\pi)^{-1}-P^\ast_\pi$, with an error of order $1-\gamma$. Multiplying by $r_\pi$,

```math
v^\gamma_\pi=\frac{g_\pi}{1-\gamma}\mathbf 1+h_\pi+O(1-\gamma),\qquad h_\pi=H_\pi r_\pi .
```

(This is a proof sketch for the aperiodic unichain case; Puterman, 1994, §8.2 gives the general statement with Cesàro limits.)

**Blackwell optimality.** Blackwell (1962) proved that there is a discount $\gamma_0<1$ and a deterministic stationary policy that is optimal for every $\gamma\in(\gamma_0,1)$. *Proof sketch.* Each $v^\gamma_\pi=(I-\gamma P_\pi)^{-1}r_\pi$ is, by Cramer's rule, a vector of rational functions of $\gamma$. Two distinct rational functions agree at only finitely many points, and there are finitely many deterministic policies, so beyond the last crossing point a single policy dominates. By the Laurent expansion, a Blackwell-optimal policy maximizes the gain, and among gain-optimal policies it maximizes the bias. The practical reading: for discounts close enough to 1, the discounted optimum is the long-run optimum; for smaller discounts it can be a myopic policy, and the threshold is problem-dependent.

The laboratory uses a six-state, three-action unichain MDP in which action 0 pays more immediately. Scanning 500 discounts between 0.5 and 0.999, the optimal policy is $(0,0,1,2,0,0)$ up to $\gamma\approx0.881$ and $(0,1,1,2,0,0)$ above it; enumerating all 729 deterministic policies confirms that the second is the gain-optimal one, with gain $0.8996$, which relative value iteration also reaches. The Laurent expansion's error terms shrink linearly in $1-\gamma$: $\Vert(1-\gamma)v^\gamma-g\Vert_\infty$ is $3.2\times10^{-2}$, $3.1\times10^{-3}$ and $3.1\times10^{-4}$ at $\gamma=0.9$, $0.99$, $0.999$, and $\Vert v^\gamma-g/(1-\gamma)-h\Vert_\infty$ is $1.5\times10^{-2}$, $1.6\times10^{-3}$ and $1.6\times10^{-4}$.

```python
# Average reward, the Laurent expansion and Blackwell optimality on a small unichain MDP.
import numpy as np, itertools
def t27_average_reward_checks():
    r = np.random.default_rng(2702)
    S, A = 6, 3
    P = r.dirichlet(np.ones(S) * 0.5, size=(S, A)); R = r.uniform(size=(S, A))
    R[:, 0] += 0.4 * r.uniform(size=S)                      # action 0 pays now, often at the cost of later states
    def gain_bias(pi):
        Pp = P[np.arange(S), pi]; rp = R[np.arange(S), pi]
        w, vecs = np.linalg.eig(Pp.T); d = np.real(vecs[:, np.argmin(abs(w - 1))]); d /= d.sum()
        g = d @ rp
        # Poisson equation g 1 + h = r + P h with normalisation d.h = 0.
        h = np.linalg.solve(np.eye(S) - Pp + np.outer(np.ones(S), d), rp - g)
        return g, h, Pp, rp
    pols = list(itertools.product(range(A), repeat=S))
    gains = np.array([gain_bias(np.array(p))[0] for p in pols])
    best = np.array(pols[gains.argmax()])
    switches = []; prev = None
    for gam in np.linspace(0.5, 0.999, 500):
        v = np.zeros(S)
        for _ in range(20000):
            vn = (R + gam * P @ v).max(1)
            if np.abs(vn - v).max() < 1e-12: break
            v = vn
        pi = (R + gam * P @ v).argmax(1)
        if prev is None or (pi != prev).any(): switches.append((round(float(gam), 3), pi.copy()))
        prev = pi
    g, h, Pp, rp = gain_bias(prev)
    lau = []
    for gam in (0.9, 0.99, 0.999):
        v = np.linalg.solve(np.eye(S) - gam * Pp, rp)
        lau.append((gam, np.abs((1 - gam) * v - g).max(), np.abs(v - g / (1 - gam) - h).max()))
    # Relative value iteration converges to the optimal gain without discounting.
    v = np.zeros(S)
    for _ in range(2000):
        Tv = (R + P @ v).max(1); g_rvi = Tv[0]; v = Tv - Tv[0]
    return gains.max(), best, switches, lau, g_rvi
t27_gstar, t27_best, t27_switches, t27_lau, t27_grvi = t27_average_reward_checks()
for gam, pi in t27_switches: print("discount %.3f: optimal policy %s" % (gam, pi))
print("gain-optimal policy over all 729:", t27_best, " optimal gain %.4f, relative VI gain %.4f" % (t27_gstar, t27_grvi))
for gam, e1, e2 in t27_lau: print("gamma %.3f: |(1-g)v - gain| = %.1e, |v - gain/(1-g) - h| = %.1e" % (gam, e1, e2))
assert (t27_switches[-1][1] == t27_best).all() and abs(t27_gstar - t27_grvi) < 1e-9
```

### TD learning as stochastic approximation

Robbins and Monro (1951) studied iterations of the form

```math
\theta_{t+1}=\theta_t+\alpha_t\big(h(\theta_t)+M_{t+1}\big),
```

where $h$ is a deterministic mean field and $M_{t+1}$ is noise with zero conditional mean given the past (a martingale difference). The *ODE method* (Ljung, 1977; Borkar and Meyn, 2000) makes the convergence argument systematic. **Theorem (stated).** Suppose $h$ is Lipschitz, the steps satisfy $\sum_t\alpha_t=\infty$ and $\sum_t\alpha_t^2< \infty$, the noise has conditional variance bounded by $K(1+\Vert\theta_t\Vert^2)$, the iterates remain bounded (Borkar and Meyn give a scaling condition that implies it), and the ODE $\dot\theta=h(\theta)$ has a globally asymptotically stable equilibrium $\theta^\ast$. Then $\theta_t\to\theta^\ast$ with probability 1. The first step condition lets the iterates travel any distance; the second makes the accumulated noise $\sum_t\alpha_tM_{t+1}$ a convergent martingale, so for large $t$ the iterates follow the ODE's trajectories.

Linear TD(0) fits this template with $h(\theta)=b-A\theta$, where $A=\Phi^\top D(I-\gamma P_\pi)\Phi$ and $b=\Phi^\top Dr_\pi$ as in the projected-fixed-point section, and $M_{t+1}$ the difference between the sampled and the expected update. The ODE $\dot\theta=b-A\theta$ is globally exponentially stable exactly when every eigenvalue of $A$ has positive real part. On-policy, the earlier section proved more, $x^\top Ax\ge(1-\gamma)\Vert\Phi x\Vert_D^2>0$, so TD converges to $\theta_{\mathrm{TD}}=A^{-1}b$; with Markovian rather than independent samples the argument needs a mixing condition on the chain (Tsitsiklis and Van Roy, 1997). Tabular TD is the case $\Phi=I$. Off-policy, $D$ is the behaviour distribution and $A$ can have an eigenvalue with negative real part, as in the two-state example ($A=1-2\gamma$) and Baird's example below; the ODE is then unstable and the iterates diverge. Convergence and divergence are thus statements about one matrix.

**A finite-time bound.** Asymptotic convergence does not say how many samples are needed. Under independent sampling of $s\sim d_\pi$ and $s'\sim P_\pi(s,\cdot)$, a two-line argument gives a bound for a constant step $\alpha$. Let $e_t=\theta_t-\theta_{\mathrm{TD}}$ and $g_t$ the sampled update, with $\mathbb E[g_t\mid\theta_t]=-Ae_t$, and assume $\mathbb E[\Vert g_t\Vert^2\mid\theta_t]\le G^2$ along the path (projection onto a ball containing $\theta_{\mathrm{TD}}$, as in Bhandari, Russo and Singal, 2018, guarantees it). Let $\omega$ be the smallest eigenvalue of $\Phi^\top D\Phi$ and $\lambda=(1-\gamma)\omega$, so that $e^\top Ae\ge\lambda\Vert e\Vert^2$. Then

```math
\mathbb E\Vert e_{t+1}\Vert^2=\mathbb E\Vert e_t\Vert^2-2\alpha\thinspace\mathbb E[e_t^\top Ae_t]+\alpha^2\mathbb E\Vert g_t\Vert^2\le(1-2\alpha\lambda)\mathbb E\Vert e_t\Vert^2+\alpha^2G^2,
```

and unrolling,

```math
\mathbb E\Vert\theta_t-\theta_{\mathrm{TD}}\Vert^2\le(1-2\alpha\lambda)^t\Vert\theta_0-\theta_{\mathrm{TD}}\Vert^2+\frac{\alpha G^2}{2\lambda}.
```

The two terms are the standard trade-off: a larger step forgets the initial error faster, at rate $2\alpha\lambda$, but leaves a noise floor proportional to $\alpha$. Both scale badly as $\gamma\to1$ through $\lambda=(1-\gamma)\omega$. Decreasing steps $\alpha_t=c/(t+t_0)$ with $c$ large enough relative to $1/\lambda$, or a constant step with iterate averaging (Polyak–Ruppert), give $O(1/t)$ error; Bhandari, Russo and Singal (2018) and Srikant and Ying (2019) extend the bound to Markovian sampling at the cost of a mixing-time factor.

### How many samples do evaluation and planning need?

With a *generative model*, which returns a sample $s'\sim P(\cdot\mid s,a)$ for any queried pair, the minimax number of samples needed to find an $\varepsilon$-optimal policy is of order $\vert S\vert\vert A\vert/((1-\gamma)^3\varepsilon^2)$ up to logarithmic factors: Azar, Munos and Kappen (2013) proved the lower bound, and Agarwal, Kakade and Yang (2020) showed that the plug-in approach, which estimates $\hat P$ from $N$ samples per pair and plans in it exactly, attains it (abstract read). For policy evaluation, TD is itself minimax optimal, $\vert S\vert/((1-\gamma)^3\varepsilon^2)$ samples for an entrywise $\varepsilon$ error, while Q-learning needs $\vert S\vert\vert A\vert/((1-\gamma)^4\varepsilon^2)$ and is therefore strictly suboptimal (Li, Cai, Chen et al., 2024; Chapter 28).

*Where the powers of $`1/(1-\gamma)`$ come from (informal argument).* Values lie in $[0,1/(1-\gamma)]$, so a single sampled backup has variance up to $1/(1-\gamma)^2$, and $n$ samples give a one-step error of order $1/((1-\gamma)\sqrt n)$. The simulation lemma multiplies one-step errors by $1/(1-\gamma)$, which suggests $n\approx1/((1-\gamma)^4\varepsilon^2)$. The sharper rate uses a *total variance* identity: the variances of $V(s_{t+1})$ summed along a trajectory with weights $\gamma^{2t}$ equal the variance of the return, at most $1/(1-\gamma)^2$, rather than $1/(1-\gamma)^3$ as a per-step worst case would suggest. Bernstein-type concentration exploits this and saves one factor. Q-learning loses it again because its max over noisy estimates and its step sizes couple errors across iterations.

The laboratory checks the finite-time bound and the plug-in rate. For linear TD with four features on a 20-state chain with $\gamma=0.9$ and reward noise of standard deviation $0.5$, the constant $\lambda=(1-\gamma)\omega$ is $0.0392$, while the smallest eigenvalue of the symmetric part of $A$ is $0.393$, ten times larger, so the bound is conservative. The stationary mean squared error is $0.0616$, $0.0284$, $0.0139$ and $0.0064$ for steps $0.04$, $0.02$, $0.01$ and $0.005$: its ratio to $\alpha$ stays between $1.28$ and $1.54$, the predicted proportional noise floor, and each value lies below its bound $\alpha G^2/(2\lambda)$ ($3.03$, $1.08$, $0.46$, $0.20$). For planning, a 20-state, 3-action MDP is estimated from $N$ samples per pair; the normalized error $(1-\gamma)\Vert\hat v^\ast-v^\ast\Vert_\infty$ at $\gamma=0.9$ falls from $0.0139$ at $N=10$ to $0.0018$ at $N=640$, a factor of 7.7 for 64 times the data, close to the $\sqrt{64}=8$ of a $1/\sqrt N$ rate. The loss of the estimated model's greedy policy, averaged over ten seeds, is already zero at $N=40$ (it is $0.0005$ at $N=160$, where at least one seed picks an action whose value is slightly below the best), so the policy is identified long before the values are accurate. Random dense MDPs mix in a few steps, so they are easy instances: the $(1-\gamma)^{-3}$ rate describes the worst case, and at $\gamma=0.99$ the normalized errors here are, if anything, smaller.

```python
# Linear TD as stochastic approximation: the constant-step error floor and the finite-time bound;
# planning in an estimated model from a generative model.
import numpy as np
def t27_td_sa_checks():
    r = np.random.default_rng(2703)
    S, k, g, sig = 20, 4, 0.9, 0.5
    Pp = r.dirichlet(np.ones(S), size=S); rp = r.uniform(size=S); Phi = r.normal(size=(S, k))
    w, vecs = np.linalg.eig(Pp.T); d = np.real(vecs[:, np.argmin(abs(w - 1))]); d /= d.sum(); D = np.diag(d)
    A = Phi.T @ D @ (np.eye(S) - g * Pp) @ Phi; b = Phi.T @ D @ rp; th_star = np.linalg.solve(A, b)
    lam = (1 - g) * np.linalg.eigvalsh(Phi.T @ D @ Phi).min()
    sym_min = np.linalg.eigvalsh((A + A.T) / 2).min()
    def second_moment(th):                       # exact E||g||^2 at parameter th under i.i.d. sampling
        delta = rp[:, None] + g * (Phi @ th)[None, :] - (Phi @ th)[:, None]
        return float((d[:, None] * Pp * (delta ** 2 + sig ** 2) * (Phi ** 2).sum(1)[:, None]).sum())
    cdf = Pp.cumsum(1); out = []
    for alpha in (0.04, 0.02, 0.01, 0.005):
        rr = np.random.default_rng(27031); n = int(60 / alpha) * 40
        ss = rr.choice(S, size=n, p=d); uu = rr.random(n); noise = rr.normal(0, sig, n)
        th = np.zeros(k); errs = []; G2 = 0.0
        for t in range(n):
            s = ss[t]; s2 = min(np.searchsorted(cdf[s], uu[t]), S - 1)
            delta = rp[s] + noise[t] + g * Phi[s2] @ th - Phi[s] @ th
            th = th + alpha * delta * Phi[s]
            if t % 500 == 0: G2 = max(G2, second_moment(th))
            if t > n // 2: errs.append(((th - th_star) ** 2).sum())
        out.append((alpha, np.mean(errs), alpha * G2 / (2 * lam)))
    return lam, sym_min, out
def t27_generative_model_checks():
    r = np.random.default_rng(2704); S, A = 20, 3; res = {}
    P = r.dirichlet(np.ones(S) * 0.3, size=(S, A)); R = r.uniform(size=(S, A))
    for g in (0.9, 0.99):
        def vi(PP):
            v = np.zeros(S)
            for _ in range(int(40 / (1 - g))): v = (R + g * PP @ v).max(1)
            return v, (R + g * PP @ v).argmax(1)
        vstar, _ = vi(P)
        for N in (10, 40, 160, 640):
            errs = []
            for seed in range(10):
                rr = np.random.default_rng(1000 * N + seed)
                Phat = np.stack([[rr.multinomial(N, P[s, a]) / N for a in range(A)] for s in range(S)])
                vhat, pi = vi(Phat)
                vpi = np.linalg.solve(np.eye(S) - g * P[np.arange(S), pi], R[np.arange(S), pi])
                errs.append((np.abs(vhat - vstar).max() * (1 - g), np.abs(vstar - vpi).max() * (1 - g)))
            res[(g, N)] = np.mean(errs, 0)
    return res
t27_lam, t27_symmin, t27_sa = t27_td_sa_checks()
print("lambda = (1-gamma) * min eig(Phi'D Phi) = %.4f <= min eig of sym(A) = %.4f" % (t27_lam, t27_symmin))
for a, mse, bnd in t27_sa: print("alpha %.3f: stationary E||theta - theta*||^2 = %.4f, MSE/alpha = %.2f, bound alpha G^2/(2 lambda) = %.2f" % (a, mse, mse / a, bnd))
assert all(mse <= bnd for _, mse, bnd in t27_sa) and t27_lam <= t27_symmin
t27_gm = t27_generative_model_checks()
for (g, N), (e1, e2) in t27_gm.items(): print("gamma %.2f, N=%4d per pair: (1-g)|Vhat* - V*| = %.4f, (1-g)|V* - V^pihat| = %.4f" % (g, N, e1, e2))
```

### LSTD: solving for the TD fixed point directly

TD(0) approaches $\theta_{\mathrm{TD}}=A^{-1}b$ by small steps. Least-squares TD (Bradtke and Barto, 1996; Boyan, 2002) instead estimates $A$ and $b$ from the same $n$ transitions and solves:

```math
\hat A=\frac1n\sum_{i=1}^n\phi(s_i)\big(\phi(s_i)-\gamma\phi(s_i')\big)^\top,\qquad\hat b=\frac1n\sum_{i=1}^n\phi(s_i)r_i,\qquad\hat\theta=\hat A^{-1}\hat b .
```

It has no step size, uses every sample in every coordinate, and is consistent for the TD fixed point, not for the least-squares fit of $v_\pi$. Its costs are $O(k^2)$ memory and $O(k^2)$ per sample with a Sherman–Morrison update of $\hat A^{-1}$, against $O(k)$ for TD, so it suits a few thousand features, not the millions of a deep network. $\hat A$ is not symmetric and can be ill conditioned with few samples, so a small ridge term is added. LSTD has a model-based reading: its solution equals the exact value function of the least-squares linear model of the feature dynamics (Parr et al., 2008), so it is to TD what the certainty-equivalence estimate is to batch TD. LSPE and the LSTD-Q of least-squares policy iteration (Lagoudakis and Parr, 2003) use the same statistics for control.

In the laboratory, on the 20-state problem above, with 20 seeds per sample size, LSTD's median squared distance to $\theta_{\mathrm{TD}}$ is $0.0643$, $0.0058$ and $0.0004$ after 100, 1,000 and 10,000 transitions. TD(0) with the best of three constant steps reaches $0.2264$, $0.0281$ and $0.0048$, and the best step changes with the sample size (0.03, 0.01 and 0.003 respectively), which is the practical cost of the step-size trade-off of the previous subsection.

```python
# LSTD against TD(0) from the same samples.
import numpy as np
def t27_lstd_checks():
    r = np.random.default_rng(2705)
    S, k, g, sig = 20, 4, 0.9, 0.5
    Pp = r.dirichlet(np.ones(S), size=S); rp = r.uniform(size=S); Phi = r.normal(size=(S, k))
    w, vecs = np.linalg.eig(Pp.T); d = np.real(vecs[:, np.argmin(abs(w - 1))]); d /= d.sum(); D = np.diag(d)
    th_star = np.linalg.solve(Phi.T @ D @ (np.eye(S) - g * Pp) @ Phi, Phi.T @ D @ rp); cdf = Pp.cumsum(1)
    res = {}
    for n in (100, 1000, 10000):
        e_lstd, e_td = [], {a: [] for a in (0.003, 0.01, 0.03)}
        for seed in range(20):
            rr = np.random.default_rng(seed + 100 * n)
            ss = rr.choice(S, size=n, p=d); s2 = np.minimum((cdf[ss] < rr.random(n)[:, None]).sum(1), S - 1)
            rew = rp[ss] + rr.normal(0, sig, n)
            Ahat = Phi[ss].T @ (Phi[ss] - g * Phi[s2]) / n; bhat = Phi[ss].T @ rew / n
            e_lstd.append(((np.linalg.solve(Ahat + 1e-6 * np.eye(k), bhat) - th_star) ** 2).sum())
            for a in e_td:
                th = np.zeros(k)
                for t in range(n): th += a * (rew[t] + g * Phi[s2[t]] @ th - Phi[ss[t]] @ th) * Phi[ss[t]]
                e_td[a].append(((th - th_star) ** 2).sum())
        res[n] = (np.median(e_lstd), {a: np.median(v) for a, v in e_td.items()})
    return res
t27_lstd = t27_lstd_checks()
for n, (el, et) in t27_lstd.items(): print("n=%5d: median ||theta - theta_TD||^2 LSTD %.4f; TD(0) steps 0.003/0.01/0.03: %s" % (n, el, " / ".join("%.4f" % v for v in et.values())))
```

### Gradient-TD: descending the projected Bellman error

Semi-gradient TD diverges off-policy because it is not the gradient of anything. Gradient-TD methods (Sutton, Maei et al., 2009) choose an objective whose minimizer is the TD fixed point and descend it. The *mean squared projected Bellman error* is

```math
\mathrm{MSPBE}(\theta)=\Vert\Phi\theta-\Pi_DT^\pi\Phi\theta\Vert_D^2=(b-A\theta)^\top C^{-1}(b-A\theta),\qquad C=\Phi^\top D\Phi,
```

where the second form follows from $\Pi_D=\Phi C^{-1}\Phi^\top D$ and $\Phi^\top D(T^\pi\Phi\theta-\Phi\theta)=b-A\theta=\mathbb E[\delta\phi]$. It is zero exactly at the TD fixed point when that point exists. Its gradient,

```math
-\tfrac12\nabla\mathrm{MSPBE}=A^\top C^{-1}(b-A\theta)=\mathbb E\big[(\phi-\gamma\phi')\phi^\top\big]\thinspace C^{-1}\mathbb E[\delta\phi],
```

is a product of expectations, which a single sample cannot estimate without bias (the double-sampling problem of the residual-gradient method). The fix is a second weight vector $w$ that tracks $C^{-1}\mathbb E[\delta\phi]$, the least-squares regression of the TD error on the features, updated by $w\leftarrow w+\beta(\delta-\phi^\top w)\phi$. Then

```math
\text{GTD2:}\quad\theta\leftarrow\theta+\alpha(\phi-\gamma\phi')(\phi^\top w),\qquad
\text{TDC:}\quad\theta\leftarrow\theta+\alpha\big(\delta\phi-\gamma\phi'(\phi^\top w)\big),
```

where TDC rewrites the same expected direction as the TD update plus a correction. Off-policy, each update is multiplied by the importance ratio $\rho_t=\pi(a_t\mid s_t)/\mu(a_t\mid s_t)$. Equivalently, the pair $(\theta,w)$ runs gradient descent–ascent on the linear saddle-point problem $\min_\theta\max_w\thinspace w^\top(b-A\theta)-\frac12w^\top Cw$, whose inner maximum is $\frac12\mathrm{MSPBE}$; this explains why both updates converge under a two-timescale step condition or, for GTD2, with a single timescale (Sutton et al., 2009; Qian and Zhang, 2025, revisit a related design). *Emphatic TD* (Sutton, Mahmood and White, 2016) takes a different route: it reweights each update by a follow-on trace so that the effective $A$ becomes positive definite, restoring the on-policy stability argument at the cost of high-variance weights.

**Baird's counterexample.** Seven states, eight weights: states 1–6 have features $2e_i+e_8$, state 7 has $e_7+2e_8$; all rewards are zero, so the true values are zero and representable. The behaviour policy visits the states uniformly, the target policy always moves to state 7, and $\gamma=0.99$. The laboratory forms the expected updates exactly. The smallest real part of an eigenvalue of $A$ is $-0.2393$, so the ODE is unstable, and semi-gradient TD from Baird's initial weights drives the largest value to 677 within 1,000 expected updates at $\alpha=0.01$. GTD2 and TDC reduce the largest value from 12 to $1.94$ in 20,000 updates and then crawl: the smallest nonzero eigenvalue of $A^\top C^{-1}A$, which sets the slowest rate of the expected dynamics, is $2.37\times10^{-5}$, a time constant of about $1/(\alpha\cdot2.37\times10^{-5})\approx4\times10^6$ updates. Gradient-TD trades divergence for slowness on ill-conditioned problems, which is one reason it is rarely used in deep RL.

### Target networks, regularization and deep TD, 2023–2026

A target network frozen for $K$ steps interpolates between semi-gradient TD ($K=1$) and fitted evaluation ($K\to\infty$), in which each period solves the regression onto the frozen targets exactly. For linear features with an $\ell_2$ penalty $\lambda$, the fitted map is

```math
\bar\theta\mapsto(C+\lambda I)^{-1}\Phi^\top D\big(r_\pi+\gamma P_\pi\Phi\bar\theta\big),
```

which converges if and only if the spectral radius of $\gamma(C+\lambda I)^{-1}\Phi^\top DP_\pi\Phi$ is below one. A target network alone therefore cannot repair every deadly-triad example: in the two-state example ($V=(\theta,2\theta)$, only state 1 updated) the map is $\bar\theta\mapsto2\gamma\bar\theta/(1+\lambda)$, divergent for $\gamma>1/2$ without a penalty. What the target network changes is the *question*: convergence becomes a property of a regression map, which conditioning and regularization can control, rather than of the non-symmetric matrix $A$. Fellows, Smith and Whiteson (2023) formalized this "partially fitted" view and concluded that target networks mitigate poor conditioning of the TD Jacobian and that, under regularity conditions and a well-tuned update period, convergence holds even off-policy with nonlinear function approximation (abstract read). Gallici et al. (2024) proved that regularization such as LayerNorm can make TD provably convergent without either a target network or a replay buffer, even off-policy, and built PQN, a Q-learning agent with vectorized environments and no target network, reporting performance competitive with Rainbow on Atari at up to fifty times the speed of DQN (abstract read). Lim and Lee (2025) show that off-policy $n$-step TD with linear features converges once $n$ is large enough (abstract read), consistent with the intuition that longer returns weaken the bootstrapped feedback. The implicit-under-parameterization result of Kumar et al. (2020), in which repeated regression onto bootstrapped targets lowers the rank of the learned features, and value learning by classification (Farebrother et al., 2024) are treated with deep Q-learning in Chapter 28. Temporal-difference flows (Farebrother et al., 2025) apply TD targets to a generative model of future states, learning a geometric-horizon model with flow matching instead of unrolling a one-step model (abstract read).

The laboratory iterates the two-state example with $\gamma=0.9$ and a target held for $K$ steps of size $0.05$. Without a penalty the value grows by a factor of $1.040$, $1.321$ and $1.800$ per period for $K=1$, 10 and 1,000: a longer period only brings the growth closer to the fitted map's $2\gamma=1.8$. With $\lambda=0.5$ the factors are $1.015$, $1.108$ and $1.200$, still divergent since $2\gamma/(1+\lambda)=1.2$. With $\lambda=1$ they are $0.990$, $0.935$ and $0.900$: the iteration converges, faster with longer periods, toward the fixed point of the *regularized* problem, which in general is biased toward zero.

```python
# Gradient-TD on Baird's counterexample, and a frozen target with an L2 penalty on the two-state example.
import numpy as np
def t27_baird_checks():
    # Baird (1995): 7 states, 8 weights, zero rewards; behaviour uniform over states, target always goes to state 7.
    Phi = np.zeros((7, 8))
    for i in range(6): Phi[i, i] = 2; Phi[i, 7] = 1
    Phi[6, 6] = 1; Phi[6, 7] = 2
    g = 0.99; d = np.full(7, 1 / 7); D = np.diag(d)
    P = np.zeros((7, 7)); P[:, 6] = 1                          # target-policy transitions
    A = Phi.T @ D @ (np.eye(7) - g * P) @ Phi; C = Phi.T @ D @ Phi
    th0 = np.array([1, 1, 1, 1, 1, 1, 10, 1.0]); alpha = 0.01; out = {}
    th = th0.copy()
    for t in range(1000): th = th - alpha * A @ th                 # expected semi-gradient TD
    out["TD"] = np.abs(Phi @ th).max()
    th, wv = th0.copy(), np.zeros(8)                               # expected GTD2 / TDC with secondary weights
    for t in range(20000):
        delta_feat = -A @ th                                       # E[delta phi]
        th = th + alpha * (A.T @ wv)                               # GTD2: E[(phi - g phi') phi' w] = A' w
        wv = wv + 0.1 * (delta_feat - C @ wv)
    out["GTD2"] = np.abs(Phi @ th).max()
    th, wv = th0.copy(), np.zeros(8)
    for t in range(20000):
        delta_feat = -A @ th
        th = th + alpha * (delta_feat - g * Phi.T @ P.T @ D @ Phi @ wv)   # TDC: E[delta phi - g phi' (phi^T w)]
        wv = wv + 0.1 * (delta_feat - C @ wv)
    out["TDC"] = np.abs(Phi @ th).max()
    # Two-state example of Chapter 27 (values theta, 2 theta; only state 1 is updated): a target frozen for K steps,
    # with an L2 penalty lam, maps theta_bar to m(K, lam) * theta_bar per period.
    rho = {}
    for lam in (0.0, 0.5, 1.0):
        for K in (1, 10, 1000):
            th_b = 1.0
            for period in range(50):
                th_ = th_b
                for _ in range(K): th_ += 0.05 * (0.9 * 2 * th_b - th_ - lam * th_)
                th_b = th_
            rho[(lam, K)] = abs(th_b) ** (1 / 50)
    slow = np.linalg.eigvalsh(A.T @ np.linalg.pinv(C) @ A)
    out["slowest GTD mode"] = slow[slow > 1e-9].min()
    return out, np.linalg.eigvals(A).real.min(), rho
t27_baird, t27_baird_eig, t27_rho = t27_baird_checks()
print("Baird: min real eigenvalue of A = %.4f; max |value| after expected updates: %s" % (t27_baird_eig, {k: "%.3g" % v for k, v in t27_baird.items()}))
for (lam, K), m in t27_rho.items(): print("two-state, gamma 0.9, penalty %.1f, target period %4d: growth factor per period %.3f" % (lam, K, m))
assert t27_baird["TD"] > 100 and t27_baird["GTD2"] < 3 and t27_baird["TDC"] < 3 and t27_baird_eig < 0
```

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# A small gridworld MDP: 4x4, terminal goal at (3,3) with reward +1, step cost -0.04, slippery moves.
H = W = 4; nS = H * W; nA = 4; gamma = 0.95
moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]
goal = nS - 1
P = np.zeros((nS, nA, nS)); R = np.full((nS, nA), -0.04)
for s in range(nS):
    if s == goal: P[s, :, s] = 1.0; R[s] = 0.0; continue
    r, c = divmod(s, W)
    for a in range(nA):
        for da, prob in [(a, 0.8), ((a + 1) % 4, 0.1), ((a + 3) % 4, 0.1)]:   # slip sideways
            nr, nc = r + moves[da][0], c + moves[da][1]
            s2 = nr * W + nc if 0 <= nr < H and 0 <= nc < W else s
            P[s, a, s2] += prob
        R[s, a] += 1.0 * P[s, a, goal]                                     # +1 for reaching the goal

def evaluate_exact(pi):                        # v = (I - gamma P_pi)^{-1} r_pi
    if pi.shape != (nS, nA) or not np.all(pi >= 0) or not np.allclose(pi.sum(1), 1):
        raise ValueError("each state needs a normalized action distribution")
    P_pi = np.einsum("sa,sat->st", pi, P); r_pi = (pi * R).sum(1)
    return np.linalg.solve(np.eye(nS) - gamma * P_pi, r_pi)

def value_iteration(tol=1e-10):
    v = np.zeros(nS); k = 0
    while True:
        q = R + gamma * P @ v; v_new = q.max(1); k += 1
        if np.abs(v_new - v).max() < tol: return v_new, q.argmax(1), k
        v = v_new

def policy_iteration():
    pi = np.full((nS, nA), 1 / nA); it = 0
    while True:
        v = evaluate_exact(pi); q = R + gamma * P @ v
        new = np.eye(nA)[q.argmax(1)]; it += 1
        if np.array_equal(new, pi): return v, q.argmax(1), it
        pi = new

v_vi, pol_vi, k = value_iteration(); v_pi, pol_pi, it = policy_iteration()
print("value iteration sweeps:", k, " policy iteration iterations:", it, " same values:", np.allclose(v_vi, v_pi))

# Contraction: ||T v - T u|| <= gamma ||v - u||.
u, w = rng.normal(size=nS), rng.normal(size=nS)
T = lambda v: (R + gamma * P @ v).max(1)
print("contraction ratio:", np.abs(T(u) - T(w)).max() / np.abs(u - w).max(), "<=", gamma)

# Sampled episodes under the optimal policy; MC, TD(0), and TD(lambda) prediction of V^pi.
def episode(pi_det, start=0, max_steps=200):
    s, traj = start, []
    for _ in range(max_steps):
        a = pi_det[s]; s2 = rng.choice(nS, p=P[s, a]); traj.append((s, R[s, a], s2, s2 == goal)); s = s2
        if s == goal: break
    return traj
pi_onehot = np.eye(nA)[pol_vi]; v_true = evaluate_exact(pi_onehot)

def mc(n_ep=3000, alpha=0.02):
    V = np.zeros(nS)
    for _ in range(n_ep):
        G = 0.0
        for s, r, s2, done in reversed(episode(pol_vi, start=rng.integers(nS - 1))):
            G = r + gamma * G; V[s] += alpha * (G - V[s])
    return V
def td_lambda(lam, n_ep=3000, alpha=0.02):
    V = np.zeros(nS)
    for _ in range(n_ep):
        e = np.zeros(nS)
        for s, r, s2, done in episode(pol_vi, start=rng.integers(nS - 1)):
            delta = r + (0.0 if done else gamma * V[s2]) - V[s]
            e *= gamma * lam; e[s] += 1.0
            V += alpha * delta * e
    return V
for name, V in [("MC", mc()), ("TD(0)", td_lambda(0.0)), ("TD(0.8)", td_lambda(0.8))]:
    print(f"{name:8s} max error vs exact V^pi: {np.abs(V - v_true)[:-1].max():.4f}")

# GAE uses the final observation before reset for next_values at a truncation.
def gae(rewards, values, next_values, terminated, truncated=None, gamma=0.99, lam=0.95):
    rewards = np.asarray(rewards, dtype=float)
    terminated = np.asarray(terminated, dtype=bool)
    if truncated is None:
        truncated = np.zeros_like(terminated)
    boundaries = terminated | np.asarray(truncated, dtype=bool)
    adv = np.empty_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        bootstrap = 0.0 if terminated[t] else gamma * next_values[t]
        delta = rewards[t] + bootstrap - values[t]
        last = delta if boundaries[t] else delta + gamma * lam * last
        adv[t] = last
    return adv


r = rng.normal(size=6)
v = rng.normal(size=6)
nv = np.r_[v[1:], 0.0]
terminated = np.array([False, False, False, False, False, True])
a = gae(r, v, nv, terminated)
deltas = r + 0.99 * nv * (~terminated) - v
direct = np.array([sum((0.99 * 0.95) ** l * deltas[t + l] for l in range(6 - t)) for t in range(6)])
np.testing.assert_allclose(a, direct)

truncated_example = gae(
    rewards=[1, 10],
    values=[2, 0],
    next_values=[4, 100],
    terminated=[False, True],
    truncated=[True, False],
    gamma=0.9,
    lam=0.8,
)
np.testing.assert_allclose(truncated_example, [2.6, 10.0])
print("GAE matches the discounted error sum and respects truncation boundaries")
```

### Trace a stochastic transition and an episode boundary

Take two nonterminal states, A and B, and one terminal state. From A the only action yields 4 and terminates with probability $1/4$. Otherwise it moves to B with reward 0. From B, the only action yields 2 and terminates. The discount is $1/2$. Start from the value estimates $V(A)=V(B)=0$. A synchronous sweep uses the old $V(B)=0$ when updating A, so the first sweep gives $(1,2)$. On a second sweep A uses $V(B)=2$, giving $1+(3/4)(1/2)(2)=1.75$. An in-place sweep visiting B first reaches $(1.75,2)$ in one sweep. The immediate reward on the terminal branch still counts. Only its bootstrap is zero. For comparison, a shortest-path table can propagate known costs in dependency order. A continuing stochastic problem may revisit either state and generally requires iteration or solving simultaneous equations.

**First visit versus every visit.** Let one episode visit states $(A,B,A)$ before terminating and receive rewards $(0,1,2)$, with the same discount $1/2$. Working backward gives returns 2, $1+2/2=2$, and $0+2/2=1$. The first visit to A is the earliest in time, so first-visit MC contributes just 1 for A in this episode. Every-visit MC contributes both 1 and 2. A backward loop that marks the first A it encounters would mistakenly use the last visit.

```python
import numpy as np

def sweep(values, in_place):
    updated = values.copy()
    updated[1] = 2
    source = updated if in_place else values
    updated[0] = 0.25 * 4 + 0.75 * 0.5 * source[1]
    return updated

assert np.array_equal(sweep(np.zeros(2), False), [1, 2])
assert np.array_equal(sweep(np.zeros(2), True), [1.75, 2])
assert np.array_equal(sweep(sweep(np.zeros(2), False), False), [1.75, 2])
```

## Interview questions with model answers

**"Derive the Bellman equation for $V^\pi$."** From $G_t=r_{t+1}+\gamma G_{t+1}$, take the expectation conditioned on $s_t=s$ under $\pi$: $V^\pi(s)=\sum_a\pi(a\mid s)[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')]$.

**"Why does value iteration converge?"** The optimality operator is a $\gamma$-contraction in the max norm, so by Banach's theorem it has a unique fixed point and iterates converge geometrically at rate $\gamma$.

**"TD versus Monte Carlo?"** MC uses complete returns: unbiased, high variance, needs episode ends, no Markov assumption. TD bootstraps one step: biased by current estimates, low variance, online, exploits Markov structure. $n$-step and TD($\lambda$) interpolate.

**"What goes wrong if you treat time-limit truncation as termination?"** The target omits the value of the next state, teaching the agent that the episode ends at the time limit; values near the limit are biased low and behaviour becomes time-dependent. Bootstrap at truncation.

**"Explain GAE and the role of $\lambda$."** It averages $n$-step advantage estimates with weights $(1-\lambda)\lambda^{n-1}$, equivalent to a discounted sum of TD errors with factor $\gamma\lambda$; $\lambda$ trades the bias of bootstrapping against the variance of long returns.

**"Why is semi-gradient TD not gradient descent?"** It ignores the dependence of the bootstrapped target on the parameters, so it does not minimize a fixed objective; it can diverge off-policy with function approximation.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Reinforcement-learning interviews at research labs usually start from the Bellman equations and then test whether the candidate can prove the standard results and recognize the assumptions behind them.

**Q1 (math). "Prove that the Bellman optimality operator is a contraction, and say how many iterations value iteration needs."** Define $(TV)(s)=\max_a[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')]$. For two value functions $V,W$ and any state, $\vert(TV)(s)-(TW)(s)\vert\le\max_a\gamma\sum_{s'}P(s'\mid s,a)\vert V(s')-W(s')\vert\le\gamma\Vert V-W\Vert_\infty$, using $\vert\max_af(a)-\max_ag(a)\vert\le\max_a\vert f(a)-g(a)\vert$. So $\Vert TV-TW\Vert_\infty\le\gamma\Vert V-W\Vert_\infty$, and by the Banach fixed-point theorem $T$ has a unique fixed point $V^\ast$ to which iteration converges geometrically: $\Vert V_k-V^\ast\Vert_\infty\le\gamma^k\Vert V_0-V^\ast\Vert_\infty$. With rewards in $[0,R_{\max}]$ and $V_0=0$, the initial error is at most $R_{\max}/(1-\gamma)$, so reaching error $\epsilon$ takes $k\ge\log(R_{\max}/(\epsilon(1-\gamma)))/\log(1/\gamma)\approx\frac{1}{1-\gamma}\log\frac{R_{\max}}{\epsilon(1-\gamma)}$ iterations. For $\gamma=0.99$, $R_{\max}=1$, and $\epsilon=0.01$, that is 917 iterations. The $1/(1-\gamma)$ factor is the effective horizon (Q3), and it appears in almost every sample-complexity bound in RL.

**Q2 (math). "Why does policy iteration terminate in finitely many steps?"** Policy iteration alternates evaluation, computing $V^{\pi}$ exactly, and greedy improvement, $\pi'(s)=\arg\max_aQ^\pi(s,a)$. The policy improvement theorem shows $V^{\pi'}\ge V^\pi$ componentwise: since $Q^\pi(s,\pi'(s))\ge V^\pi(s)$ for every $s$, unrolling the Bellman equation for $\pi'$ gives $V^{\pi'}(s)\ge V^\pi(s)$, with strict inequality somewhere unless $\pi$ is already optimal. A finite MDP has finitely many deterministic policies, $\vert A\vert^{\vert S\vert}$, and no policy can repeat because the values strictly increase, so the algorithm stops after finitely many iterations at a policy satisfying the Bellman optimality equation. In practice it converges in very few iterations, often fewer than ten, although each one requires solving a linear system of size $\vert S\vert$; modified policy iteration, with a few evaluation sweeps instead of an exact solve, interpolates between policy and value iteration.

**Q3 (depth). "What does the discount factor mean, and what is the effective horizon of $\gamma=0.99$?"** Three readings are useful. Mathematically, discounting makes infinite sums finite and the Bellman operator a contraction. Probabilistically, a discounted problem is equivalent to an undiscounted one in which the episode terminates with probability $1-\gamma$ at each step, so the expected horizon is $1/(1-\gamma)$: 100 steps for $\gamma=0.99$, 1,000 for $0.999$. Practically, $\gamma$ is a bias–variance knob: a smaller $\gamma$ gives lower-variance returns and faster credit assignment but a myopic objective that may differ from the true one, so in many applications $\gamma$ is a hyperparameter of the algorithm rather than part of the problem. A reward arriving $k$ steps in the future is weighted by $\gamma^k$; with $\gamma=0.99$ a reward 100 steps away counts $0.37$ as much, and one 500 steps away only $0.0066$. Tasks whose relevant consequences unfold over thousands of steps therefore need either $\gamma$ very close to one, with the variance that implies, or temporal abstraction.

**Q4 (math). "Prove that potential-based reward shaping does not change the optimal policy."** Shape the reward as $r'(s,a,s')=r(s,a,s')+\gamma\Phi(s')-\Phi(s)$ for any potential function $\Phi$ (with $\Phi=0$ at terminal states). Along any trajectory, the shaping terms telescope: $\sum_t\gamma^t(\gamma\Phi(s_{t+1})-\Phi(s_t))=-\Phi(s_0)$ in the limit. So the shaped return of every trajectory starting from $s$ equals the original return minus $\Phi(s)$, and $Q'^{\pi}(s,a)=Q^\pi(s,a)-\Phi(s)$ for every policy. Subtracting a function of the state alone does not change the argmax over actions, so the optimal policies are identical (Ng, Harada, and Russell, 1999), who also showed that potential-based shaping is the only form with this guarantee for all MDPs. Non-potential shaping, such as a bonus for being near the goal that is not of this form, can create loops in which the agent collects shaping reward forever, the classic example being a bicycle agent that rides in circles. A good potential is an estimate of $V^\ast$, which is why shaping with a heuristic value speeds up learning.

**Q5 (depth). "Does TD learning converge to the same answer as Monte Carlo?"** In the tabular case with sufficient exploration and decreasing step sizes, both converge to $V^\pi$. With finite data processed repeatedly (batch updating), they converge to different answers. Batch Monte Carlo converges to the values that minimize squared error on the observed returns. Batch TD(0) converges to the value function of the maximum-likelihood Markov model estimated from the data, the "certainty-equivalence" estimate, which is usually better when the process is Markov because it uses the structure. Sutton and Barto's example: with episodes A, 0, B, 0 once and B, 1 six times and B, 0 once, Monte Carlo estimates $V(A)=0$ from its single return, while TD estimates $V(A)=V(B)=0.75$, because A always leads to B. With function approximation, TD converges (for linear features and on-policy sampling) to the fixed point of the projected Bellman equation, whose error is bounded by $\frac{1}{\sqrt{1-\gamma^2}}$ times the best approximation error in the appropriate norm (Tsitsiklis and Van Roy, 1997), while Monte Carlo converges to the best approximation itself.

**Q6 (math). "Show that the forward view of TD($\lambda$) with $\lambda$-returns and the backward view with eligibility traces are equivalent."** The $\lambda$-return is $G_t^\lambda=(1-\lambda)\sum_{n\ge1}\lambda^{n-1}G_t^{(n)}$, a geometric average of $n$-step returns, and it can be rewritten as $G_t^\lambda-V(s_t)=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$, where $\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t)$ is the TD error (with values held fixed during the episode). The backward view keeps an eligibility trace $e_t(s)=\gamma\lambda e_{t-1}(s)+\mathbb{1}[s_t=s]$ and updates every state by $\alpha\delta_te_t(s)$. Summing the backward updates of a state over an episode and exchanging the order of summation gives exactly $\alpha\sum_t(G_t^\lambda-V(s_t))$ over the visits, the sum of forward-view updates, for offline updating. With online updates the two differ slightly, which "true online TD($\lambda$)" corrects. $\lambda=0$ is TD(0) and $\lambda=1$ is Monte Carlo. GAE (Chapter 27's main text) uses the same geometric weighting for advantages.

**Q7 (depth). "Your environment is partially observable. What changes?"** In a POMDP the observation $o_t$ does not determine the state, so a policy that depends only on $o_t$ can be arbitrarily suboptimal, and value functions of observations are not well defined in general. The sufficient statistic is the belief state $b_t(s)=P(s_t=s\mid o_{1:t},a_{1:t-1})$, updated by Bayes' rule, and the POMDP is an MDP over beliefs, which is continuous and generally intractable to solve exactly. Practical deep RL approximates the belief with memory: stacking recent frames (as in DQN on Atari, which recovers velocities), recurrent policies (R2D2), or Transformers over the history. Other consequences are that the Markov assumption behind TD bootstrapping fails for observation-based values, which biases TD and favours Monte Carlo or longer $n$-step returns, and that information-gathering actions can be optimal although they yield no reward. Interviewers often ask for a concrete example, such as an agent that must remember which of two doors had a key.

**Q8 (math). "Write the linear program for an MDP and its dual."** The primal minimizes $\sum_s\mu_0(s)V(s)$ subject to $V(s)\ge r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$ for all $s,a$, where $\mu_0$ is any positive initial distribution: $V^\ast$ is the smallest function satisfying all Bellman inequalities. The dual maximizes $\sum_{s,a}d(s,a)r(s,a)$ over non-negative occupancy measures $d$ satisfying the flow constraints $\sum_ad(s',a)=(1-\gamma)\mu_0(s')+\gamma\sum_{s,a}P(s'\mid s,a)d(s,a)$ (with the normalization that makes $d$ a distribution); an optimal policy is recovered as $\pi(a\mid s)\propto d(s,a)$. The dual view, optimizing over state–action distributions, underlies constrained MDPs (adding linear constraints on expected costs), offline RL methods based on distribution correction (DICE), and apprenticeship learning by matching feature expectations. The LP has $\vert S\vert\vert A\vert$ constraints and is solvable in polynomial time, which shows that finite MDPs are in P, while their sample complexity is the hard part in RL.

**Q9 (stats). "In a gridworld, an agent at distance 4 from a goal that gives reward 1 and ends the episode follows the optimal policy with $\gamma=0.9$ and reward 0 elsewhere. What is the value of its state? What if each step costs $-0.1$ and $\gamma=1$?"** With zero reward elsewhere, the agent reaches the goal after 4 steps and receives 1 on the fourth transition, so $V=\gamma^3=0.729$ if the reward is attached to the transition into the goal (the usual convention, $V(s)=\sum_{t\ge0}\gamma^tr_{t+1}$). With a step cost of $-0.1$ for each of the first three steps and $+1$ on arrival, undiscounted, $V=-0.3+1=0.7$. The two formulations encourage short paths in different ways, by discounting or by costs, and they differ in how they rank paths of different lengths with intermediate rewards. Getting the indexing convention right ($\gamma^3$ or $\gamma^4$) is exactly what interviewers check; a candidate should state the convention before computing.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: contraction of the Bellman optimality operator and the iteration count.
S, A, g = 20, 3, 0.9
P = rng.random((S, A, S)); P /= P.sum(-1, keepdims=True); R = rng.random((S, A))
T = lambda V: (R + g * P @ V).max(1)
ratios = []
for _ in range(200):
    V, W = rng.standard_normal(S) * 5, rng.standard_normal(S) * 5
    ratios.append(np.abs(T(V) - T(W)).max() / np.abs(V - W).max())
print("Q1 max observed contraction ratio:", round(max(ratios), 4), "<= gamma =", g)
print("Q1 iterations for gamma=0.99, eps=0.01:", int(np.ceil(np.log(1 / (0.01 * 0.01)) / np.log(1 / 0.99))))

# Q2: policy iteration terminates in a few steps and matches value iteration.
pi = np.zeros(S, int); steps = 0
while True:
    Ppi = P[np.arange(S), pi]; Rpi = R[np.arange(S), pi]; Vpi = np.linalg.solve(np.eye(S) - g * Ppi, Rpi)
    new = (R + g * P @ Vpi).argmax(1); steps += 1
    if (new == pi).all(): break
    pi = new
V = np.zeros(S)
for _ in range(2000): V = T(V)
print("Q2 policy iteration steps:", steps, " max |V_PI - V_VI|:", np.abs(Vpi - V).max())

# Q3: weight of a reward k steps ahead.
print("Q3 0.99^100, 0.99^500:", round(0.99 ** 100, 3), round(0.99 ** 500, 4))

# Q4: potential-based shaping leaves the optimal policy unchanged and shifts Q by -Phi(s).
Phi = rng.standard_normal(S) * 3
Rs = R + g * (P @ Phi) - Phi[:, None]
def q_star(Rm):
    Q = np.zeros((S, A))
    for _ in range(3000): Q = Rm + g * P @ Q.max(1)
    return Q
Q0, Qs = q_star(R), q_star(Rs)
print("Q4 same greedy policy:", (Q0.argmax(1) == Qs.argmax(1)).all(), " max |Q' - (Q - Phi)|:", np.abs(Qs - (Q0 - Phi[:, None])).max())

# Q5: batch TD vs batch MC on Sutton and Barto's A/B example.
episodes = [[('A', 0), ('B', 0)]] + [[('B', 1)]] * 6 + [[('B', 0)]]
mc_A = 0.0; mc_B = np.mean([ep[-1][1] for ep in episodes])
V5 = {'A': 0.0, 'B': 0.0}
for _ in range(5000):
    for ep in episodes:
        for i, (s, r) in enumerate(ep):
            nxt = V5[ep[i + 1][0]] if i + 1 < len(ep) else 0.0
            V5[s] += 0.01 * (r + nxt - V5[s])
print("Q5 batch MC V(A), V(B):", mc_A, mc_B, " batch TD V(A), V(B):", round(V5['A'], 3), round(V5['B'], 3))

# Q6: offline forward (lambda-return) and backward (traces) updates are equal over an episode.
lam, gm = 0.8, 0.95; states = rng.integers(0, 5, 12); rewards = rng.standard_normal(12); Vv = rng.standard_normal(5)
vals = np.append(Vv[states], 0.0); deltas = rewards + gm * vals[1:] - vals[:-1]
fwd = np.zeros(5)
for t in range(12): fwd[states[t]] += sum((gm * lam) ** k * deltas[t + k] for k in range(12 - t))
bwd = np.zeros(5); e = np.zeros(5)
for t in range(12): e *= gm * lam; e[states[t]] += 1; bwd += deltas[t] * e
print("Q6 forward vs backward total updates:", np.abs(fwd - bwd).max())

# Q9: gridworld values.
print("Q9 gamma^3 =", round(0.9 ** 3, 3), " step-cost version:", -0.3 + 1)
```

**Q10 (math). "Prove that acting greedily on a value function with max-norm error $\varepsilon$ loses at most $2\gamma\varepsilon/(1-\gamma)$, and show the bound is tight."** Let $\pi$ be greedy for $v$, so $T^\pi v=T^\ast v$. Write $v^\ast-v_\pi=(T^\ast v^\ast-T^\ast v)+(T^\pi v-T^\pi v_\pi)$ and use the two contractions: $\Vert v^\ast-v_\pi\Vert\le\gamma\varepsilon+\gamma(\varepsilon+\Vert v^\ast-v_\pi\Vert)$, hence the bound. For tightness, a state that can stay forever for zero reward or move to an absorbing state paying $b$ per step has $v^\ast=(\gamma b/(1-\gamma),b/(1-\gamma))$; perturbing by $(+\varepsilon,-\varepsilon)$ with $b$ just below $2\varepsilon$ makes "stay" greedy and loses $\gamma b/(1-\gamma)$, the bound. The follow-up is usually "so how accurate must a critic be?": the loss is linear in the error and in the effective horizon, and the max norm is the wrong measure in practice because regression controls an average error; that is where concentrability coefficients enter (Chapter 28).

**Q11 (math). "Why does policy iteration converge in so few iterations?"** Because it is Newton's method on $F(v)=T^\ast v-v$, whose Jacobian on the region where $\pi$ is greedy is $\gamma P_\pi-I$; a Newton step from $v_k$ lands exactly on $v_{\pi_{k+1}}$. Newton's method converges superlinearly near the root, and $F$ is piecewise linear with finitely many pieces, so it terminates once the right piece is found. In the laboratory, a 300-state problem with $\gamma=0.99$ terminates after three improvements while value iteration's error is still about 72 after three sweeps. The honest complement is the worst case: Howard's policy iteration is strongly polynomial for fixed $\gamma$ (Ye, 2011), with iteration bounds of order $m/(1-\gamma)$ times a logarithm, but exponential examples exist when $\gamma$ approaches 1 with the problem size, and each iteration costs a linear solve.

**Q12 (depth). "Your task is continuing and you set $\gamma=0.999$. A colleague suggests the average-reward criterion instead. What is the difference?"** For $\gamma$ close to 1, $v^\gamma_\pi=g_\pi/(1-\gamma)+h_\pi+O(1-\gamma)$ (Laurent expansion), so discounted values are dominated by the gain and policies that differ only in their bias are separated by a term a thousand times smaller than the values, which makes learning targets large and their differences numerically tiny. Blackwell's theorem guarantees that some single policy is optimal for all $\gamma$ above a threshold, and it is gain-optimal; but the threshold is unknown, and below it the discounted optimum is myopic (in the laboratory the optimal policy changes at $\gamma\approx0.881$). The average-reward formulation optimizes the gain directly with relative value iteration or differential TD, keeps values of order one, and removes $\gamma$ as a hyperparameter; its costs are the unichain assumption and less mature deep-RL tooling.

**Q13 (math). "State a convergence theorem for linear TD and show where off-policy sampling breaks it."** Write TD as $\theta_{t+1}=\theta_t+\alpha_t(b-A\theta_t+M_{t+1})$. By the ODE method, with Robbins–Monro steps, bounded iterates and martingale-difference noise, $\theta_t$ converges to the globally stable equilibrium of $\dot\theta=b-A\theta$, which exists when all eigenvalues of $A=\Phi^\top D(I-\gamma P_\pi)\Phi$ have positive real part. On-policy, $D$ is stationary for $P_\pi$, Jensen's inequality gives $\Vert P_\pi x\Vert_D\le\Vert x\Vert_D$, and hence $x^\top Ax\ge(1-\gamma)\Vert\Phi x\Vert_D^2>0$. Off-policy, $D$ is the behaviour distribution, the Jensen step fails, and $A$ can have an eigenvalue with negative real part: $1-2\gamma$ in the two-state example, $-0.2393$ in Baird's. A finite-time version for constant steps under independent sampling is $\mathbb E\Vert\theta_t-\theta_{\mathrm{TD}}\Vert^2\le(1-2\alpha\lambda)^t\Vert\theta_0-\theta_{\mathrm{TD}}\Vert^2+\alpha G^2/(2\lambda)$ with $\lambda=(1-\gamma)\omega$. Remedies are gradient-TD (stable but slow on ill-conditioned problems), emphatic weightings, LSTD (no iteration at all) and, in deep RL, target networks combined with regularization.

## Exercises

**Exercise 27.1.** A two-state continuing MDP: from state A, reward 1 and move to B; from B, reward 0 and move to A. With $\gamma=0.9$, compute $V(A)$ and $V(B)$.

*Solution.* $V(A)=1+0.9V(B)$, $V(B)=0.9V(A)$, so $V(A)=1/(1-0.81)\approx5.26$ and $V(B)\approx4.74$.

**Exercise 27.2.** Prove that adding a constant $c$ to all rewards does not change the optimal policy of a continuing MDP, and give an episodic counterexample.

*Solution.* Every policy's value shifts by $c/(1-\gamma)$, so comparisons are unchanged. Episodic: with a positive constant, a policy that avoids the terminal state collects $c$ per step indefinitely and can become preferred to reaching a goal.

**Exercise 27.3.** Show that the $n$-step TD advantage equals the sum of discounted one-step TD errors.

*Solution.* $\sum_{l=0}^{n-1}\gamma^l(r_{t+l+1}+\gamma V(s_{t+l+1})-V(s_{t+l}))$ telescopes: each $\gamma^{l+1}V(s_{t+l+1})$ cancels the next term's $-\gamma^{l+1}V(s_{t+l+1})$, leaving the $n$-step return minus $V(s_t)$.

**Exercise 27.4.** With $\gamma=0.99$, how many value-iteration sweeps guarantee a max-norm error below $10^{-3}$ times the initial error?

*Solution.* $0.99^k\le10^{-3}$ gives $k\ge\ln(10^{-3})/\ln0.99\approx688$.

**Exercise 27.5.** An on-policy stream visits state A three quarters of the time and state B one quarter of the time. The expected return is 0 at A and 4 at B. Your regressor can predict only one constant $c$ for both states. What does every-visit Monte Carlo regression learn with enough representative data?

*Solution.* Let $G$ denote the random return. At either state, $\mathbb E[(G-c)^2\mid s]=\mathrm{Var}(G\mid s)+(V^\pi(s)-c)^2$. The variance term does not depend on $c$. The part we can change is $(3/4)c^2+(1/4)(4-c)^2$. Differentiating gives $(3/2)c+(1/2)(c-4)=2c-2$. The minimum is at $c=1$. The regression finds the best fit within its function class under the visit weights. Its two predicted values can be exact only if its class can represent both state values.

**Exercise 27.6.** Show that one step of policy iteration from $v_k$ equals a Newton step on $F(v)=T^\ast v-v$.

*Solution.* On the region where $\pi_{k+1}$ is greedy, $F(v)=r_{\pi_{k+1}}+(\gamma P_{\pi_{k+1}}-I)v$, so $v_k-(\gamma P_{\pi_{k+1}}-I)^{-1}F(v_k)=(I-\gamma P_{\pi_{k+1}})^{-1}r_{\pi_{k+1}}=v_{\pi_{k+1}}$.

**Exercise 27.7.** A two-state chain alternates deterministically between states with rewards 1 and 0. Compute its gain and bias (normalized so that $d^\top h=0$) and check the Laurent expansion against Exercise 27.1.

*Solution.* $d=(\frac12,\frac12)$, so $g=\frac12$. The Poisson equation $g+h_1=1+h_2$, $g+h_2=0+h_1$ with $h_1+h_2=0$ gives $h=(\frac14,-\frac14)$. With $\gamma=0.9$, $g/(1-\gamma)+h=(5.25,4.75)$, against the exact $(5.26,4.74)$; the difference is $O(1-\gamma)$. (This chain is periodic, so $P_\pi^t$ does not converge, but the Cesàro form of the expansion still holds.)

**Exercise 27.8.** Derive $\mathrm{MSPBE}(\theta)=(b-A\theta)^\top C^{-1}(b-A\theta)$.

*Solution.* $\Pi_D=\Phi C^{-1}\Phi^\top D$, and $\Phi\theta$ is in the span, so $\Phi\theta-\Pi_DT^\pi\Phi\theta=\Pi_D(\Phi\theta-T^\pi\Phi\theta)=-\Phi C^{-1}(b-A\theta)$. Its squared $D$-norm is $(b-A\theta)^\top C^{-1}\Phi^\top D\Phi C^{-1}(b-A\theta)=(b-A\theta)^\top C^{-1}(b-A\theta)$.

**Exercise 27.9.** For linear TD with a constant step under independent sampling, how does the stationary error scale with $\alpha$ and with $1-\gamma$ according to the bound, and what does the laboratory measure?

*Solution.* The bound's floor is $\alpha G^2/(2(1-\gamma)\omega)$: linear in $\alpha$ and inversely proportional to $1-\gamma$. The laboratory measures a ratio of stationary error to $\alpha$ between 1.28 and 1.54 across a factor of eight in $\alpha$, consistent with linear scaling, and errors 30 to 50 times below the bound, because the bound uses the worst-case constant $(1-\gamma)\omega=0.0392$ while the relevant eigenvalue is $0.393$.

## Fundamentals and follow-up

### Bellman targets

**Fundamentals.** A move gives reward 2 and reaches a state with value 6. With discount $\gamma=1/2$, compute its one-step target.

**Follow-up.** A deterministic one-state process returns to itself forever and earns reward 2 per step. Derive its value for $0\le\gamma<1$ and compare it to a three-reward truncation at $\gamma=1/2$.

### Worked solutions

**Fundamentals.** The target is current reward plus discounted continuation, $2+(1/2)6=5$.

**Follow-up.** The future from the next step has the same value $V$ because the state and transition rule repeat. Hence $V=2+\gamma V$ and $V=2/(1-\gamma)$. At discount $1/2$ the infinite value is 4. Three rewards give $2+1+1/2=3.5$. The missing continuation is discounted by $(1/2)^3$, so its value is $4/8=0.5$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., freely available from the authors), chapters 3 to 7 and 12, is the standard source for this chapter. The CS229 notes on reinforcement learning and control ([S13](source:S13)) give a compact derivation of MDPs and value iteration; the MIT 6.231 slides on dynamic programming ([B18](source:B18)) treat Bellman operators and contraction rigorously; Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) and *Algorithms for Decision Making* ([B07](source:B07)) cover the same material with modern notation and pseudocode. Primary sources: Bellman (1957); Howard (1960) for policy iteration; Sutton (1988) for TD; Tsitsiklis and Van Roy (1997); Schulman et al., "High-dimensional continuous control using generalized advantage estimation" (2016); Pardo et al., "Time limits in reinforcement learning" (2018). Theory sections: Puterman, *Markov Decision Processes* (1994), chapters 5–8 and 10 (optimality of stationary policies, policy iteration as Newton's method, average reward, Blackwell optimality); Bertsekas and Tsitsiklis, *Neuro-Dynamic Programming* (1996), for stochastic approximation; Puterman and Brumelle (1979); Blackwell, "Discrete dynamic programming" (1962); Ye (2011), Hansen, Miltersen and Zwick (2013), Scherrer (2016), Hollanders, Delvenne and Jungers (2012) and Feinberg and Huang (2014) on the complexity of policy and value iteration; Wan, Naik and Sutton (2021) on average-reward TD; Robbins and Monro (1951), Ljung (1977), Borkar and Meyn (2000); Bhandari, Russo and Singal, "A finite time analysis of temporal difference learning with linear function approximation" (2018); Srikant and Ying (2019); Azar, Munos and Kappen (2013); Agarwal, Kakade and Yang, "Model-based reinforcement learning with a generative model is minimax optimal" (2020); Li, Cai, Chen et al., "Is Q-learning minimax optimal?" (2021, journal version 2024); Bradtke and Barto (1996), Boyan (2002), Lagoudakis and Parr (2003) and Parr et al. (2008) for LSTD; Sutton, Maei et al. (2009) for GTD2 and TDC; Sutton, Mahmood and White (2016) for emphatic TD; Qian and Zhang (2025) and Lim and Lee (2025) on off-policy linear TD; Fellows, Smith and Whiteson, "Why target networks stabilise temporal difference methods" (2023); Gallici et al., "Simplifying deep temporal difference learning" (2024); Farebrother et al., "Temporal difference flows" (2025). Agarwal, Jiang, Kakade and Sun, *Reinforcement Learning: Theory and Algorithms*, covers the generative-model and policy-evaluation results in one place.
