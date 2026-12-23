# Continuous control, offline RL, imitation, and model-based RL

A robot arm must choose how strongly to turn each of its seven motors. Every motor accepts any value in a range. Even if we allow only 11 settings per motor, there are $11^7=19{,}487{,}171$ combinations, and the arm must choose again 50 times per second. The method of Chapter 28, which computes a value for every action and takes the largest, no longer works.

This chapter begins with the usual answer. One network, the *actor*, proposes a command. A second network, the *critic*, estimates how good a command is and tells the actor in which direction to change it. The next question is harder. What if the robot may not try anything, and all we have is a fixed file of old recordings? Then the critic must judge commands that nobody ever tried. That is *offline reinforcement learning*. The later sections use other sources of information: a sequence model trained on past behaviour, an expert to imitate, a learned model of the world, and skills reused from earlier tasks.

**What you should know.** You need the return, the value functions $V$ and $Q$ and the Bellman equation (Chapter 27), Q-learning with a replay buffer and target networks (Chapter 28), and the policy gradient (Chapter 29). A short reminder: $Q^\pi(s,a)$ is the expected discounted sum of future rewards if we take action $a$ in state $s$ and then follow the policy $\pi$. $V^\pi(s)$ is the same quantity when the first action also comes from $\pi$. The discount $\gamma$ lies between 0 and 1.

## Off-policy actor-critic for continuous actions

### The actor climbs the slope of the critic

With a few discrete actions, the best action is found by comparing numbers. With a continuous action, the critic $Q(s,a)$ is a curve or a surface over $a$. Finding its top at every step would be an optimization problem of its own. The idea of this section is to do that optimization slowly, during training, and to store the answer in the actor.

Let $\mu_\theta(s)$ be the action that a *deterministic* actor with parameters $\theta$ gives in state $s$. Deterministic means that the same state always gives the same action. The critic tells us the slope $\partial Q/\partial a$ at that action. If the slope is positive, a slightly larger action is better, so we change $\theta$ to make the action larger.

*By hand.* Take one state, $s=1.5$, and a one-parameter actor $\mu_\theta(s)=\theta s$ with $\theta=0.4$. The action is $0.6$. Suppose the critic is $Q(s,a)=-(a-2)^2$, so the best action is 2. The slope at $a=0.6$ is $-2(0.6-2)=2.8$. Changing $\theta$ by a small amount changes the action by $s=1.5$ times as much. The chain rule multiplies the two: $1.5\times2.8=4.2$. A gradient step with learning rate $0.1$ gives $\theta=0.4+0.42=0.82$ and the new action $1.23$. The critic's value has risen from $-1.96$ to $-0.593$.

### The deterministic policy gradient

The example used one state and a fixed critic. In a real task, changing $\theta$ has a second effect: all later actions change too. The theorem below says how to count both effects.

**Theorem (Silver et al., 2014).** Assume $0\le\gamma<1$, and assume that the actor, the mean reward $R(s,a)$ and the transition probabilities $P(s'\mid s,a)$ are differentiable, with bounded gradients. Let $J(\theta)$ be the expected discounted return from a fixed distribution of start states. Then

```math
\nabla_\theta J=\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d_\mu}\Big[D_\theta\mu_\theta(s)^\top\thinspace\nabla_aQ^\mu(s,a)\big\vert_{a=\mu_\theta(s)}\Big].
```

The notation needs three explanations. $D_\theta\mu_\theta(s)$ is the matrix of derivatives of the action, with one row per action coordinate and one column per parameter. $\nabla_aQ^\mu$ is the slope of the critic with respect to the action. $d_\mu$ is the *discounted state distribution*: the state at time $t$ is counted with weight $(1-\gamma)\gamma^t$, and these weights add up to one.

*Proof.* We write the proof for a finite number of states.

*Step 1. Start from the definition.* The value of the actor is $V^\mu(s)=Q^\mu(s,\mu_\theta(s))$. The parameter $\theta$ appears twice: in the first action, and inside $Q^\mu$ because the later actions also come from the actor.

*Step 2. The first action.* The chain rule gives

```math
g(s)=D_\theta\mu_\theta(s)^\top\nabla_aQ^\mu(s,a)\big\vert_{a=\mu_\theta(s)}.
```

This is the product we computed by hand.

*Step 3. The later actions.* Hold the first action fixed. The Bellman equation is $Q^\mu(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\mu(s')$. Reward and transition do not depend on $\theta$ once $a$ is fixed, so only $V^\mu(s')$ changes. Adding the two effects gives

```math
\nabla_\theta V^\mu(s)=g(s)+\gamma\sum_{s'}P(s'\mid s,\mu_\theta(s))\thinspace\nabla_\theta V^\mu(s').
```

*Step 4. Repeat.* The unknown gradient appears again on the right, one step later and multiplied by $\gamma$. Substituting the equation into itself gives $g$ at the first state, plus $\gamma$ times the expected $g$ at the second state, plus $\gamma^2$ times the expected $g$ at the third, and so on. What remains after $k$ substitutions is multiplied by $\gamma^k$ and goes to zero. Hence $\nabla_\theta J=\sum_{t\ge0}\gamma^t\thinspace\mathbb E_\mu[g(s_t)]$. The weights $\gamma^t$ sum to $1/(1-\gamma)$. Dividing by this sum turns them into the distribution $d_\mu$, which gives the theorem. $\square$

*In words:* average the hand calculation over the states that the actor visits.

Silver et al. also showed that the ordinary policy gradient of a Gaussian policy with mean $\mu_\theta(s)$ and variance $\sigma^2$ approaches this formula as $\sigma$ goes to zero. The practical difference is what the gradient needs. The score-function estimator of Chapter 29 needs only sampled returns, but it is noisy. The deterministic form uses the slope of the critic, so it is less noisy, but it is wrong whenever the slope is wrong.

In practice a learned critic $Q_\phi$ replaces $Q^\mu$, and the states come from a replay buffer instead of $d_\mu$. The actor evaluates its own current action at each stored state, so no correction for the old actions is needed. The states themselves are weighted differently, however, and so the usual update is an approximation of the theorem. It works well when the data cover the region near the actor's actions and the critic's slopes are accurate there.

### DDPG

*Deep deterministic policy gradient* (DDPG; Lillicrap et al., 2016) joins this actor to the machinery of deep Q-learning. A transition in the replay buffer contains the state $s$, the action $a$, the reward $r$, the next state $s'$ and a flag $d$. The flag is 1 if the task really ended and 0 otherwise. The critic is trained by regression toward a target $y$:

```math
y=r+\gamma(1-d)\thinspace Q_{\phi^-}\big(s',\mu_{\theta^-}(s')\big),\qquad\mathcal{L}(\phi)=\mathbb{E}\big[(Q_\phi(s,a)-y)^2\big].
```

The parameters with a minus sign belong to *target networks*, which are slowly moving copies of the critic and the actor. After every update they move a small fraction toward the trained networks; this is called *Polyak averaging*. The target is treated as a constant, so no gradient flows through $y$.

The actor maximizes $`\mathbb{E}_s[Q_\phi(s,\mu_\theta(s))]`$. The gradient passes through the critic to the action and from there to the actor. The critic's weights are not changed in this step.

A deterministic actor does not explore by itself, so noise is added to its action while collecting data. The output passes through a tanh and is scaled to the allowed range. Cutting the action off at the limit would be worse, because the gradient of a cut-off value is zero outside the limits, and an actor that is stuck there receives no signal to come back.

**Why DDPG is fragile.** The actor searches for the highest value of the critic. If the critic is too high somewhere by mistake, the actor moves exactly there. The wrong value then enters the target $y$ of other states, and the error spreads. This is the overestimation problem of Q-learning (Chapter 28), with gradient ascent in the place of the maximum.

### TD3

*Twin delayed DDPG* (TD3; Fujimoto, van Hoof and Meger, 2018) changes three things.

**Clipped double Q-learning.** Two critics are trained from different random starting weights. The target uses the smaller of the two target values:

```math
y=r+\gamma(1-d)\min_{i=1,2}Q_{\phi_i^-}(s',\tilde a').
```

*By hand.* Let the two target critics give $5.0$ and $4.2$, with $r=1$ and $\gamma=0.9$. The target is $1+0.9\times4.2=4.78$. The larger critic would have given $5.5$. If the task ends at this transition, the target is only the reward, 1. The minimum tends to be too low rather than too high. This is the safer side: the actor runs toward values that are too high, and it does not run toward values that are too low.

**Target policy smoothing.** A small clipped Gaussian noise is added to the target action:

```math
\tilde a'=\mathrm{clip}\big(\mu_{\theta^-}(s')+\mathrm{clip}(\epsilon,-c,c),\thinspace a_{\min},a_{\max}\big),\qquad\epsilon\sim\mathcal N(0,\sigma^2).
```

*By hand.* Suppose the critic has a false peak: it gives 9 at action $0.1$ but 4 at the neighbours $0.0$ and $0.2$. Using the peak puts 9 into the target. Averaging the three values gives $17/3=5.67$. Similar actions should have similar values, and the noise builds this belief into the target. It is a different noise from the exploration noise used when acting.

**Delayed policy updates.** The actor and the target networks are updated once for every two updates of the critics. The critic has some time to settle before the actor follows its slope.

### Soft actor-critic

DDPG and TD3 learn one action per state and add exploration from outside. *Soft actor-critic* (SAC; Haarnoja et al., 2018) learns a random policy and rewards it for staying random:

```math
J(\pi)=\mathbb{E}\Big[\sum_t\gamma^t\big(r_{t+1}+\alpha\thinspace \mathcal{H}(\pi(\cdot\mid s_t))\big)\Big].
```

$\mathcal H$ is the *entropy* of the policy, $\mathcal H(\pi)=-\mathbb E[\log\pi(a\mid s)]$ (Chapter 3). It is large when the policy spreads its probability and small when it concentrates it. The *temperature* $\alpha$ sets the price: how much reward we would give up for one more unit of entropy. The entropy term keeps the agent exploring, stops it from settling on one action too early, and keeps several equally good actions alive.

**Soft values.** The entropy bonus becomes part of the value:

```math
Q(s,a)=r(s,a)+\gamma\thinspace \mathbb{E}_{s'}\big[V(s')\big],\qquad V(s)=\mathbb{E}_{a\sim\pi}\big[Q(s,a)-\alpha\log\pi(a\mid s)\big].
```

**The best policy for a given critic.** Fix the state. We look for the policy that maximizes $`\mathbb{E}_{a\sim\pi}[Q(s,a)-\alpha\log\pi(a\mid s)]`$. The answer is the *Boltzmann distribution*, the same formula as the softmax:

```math
\pi^\ast(a\mid s)=\frac{\exp\big(Q(s,a)/\alpha\big)}{Z},\qquad Z=\sum_{a'}\exp\big(Q(s,a')/\alpha\big),\qquad V(s)=\alpha\log Z.
```

For continuous actions the sum becomes an integral over the allowed actions, and $Z$ must be finite.

*Derivation.* *Step 1.* Take the logarithm of the claimed answer: $\log\pi^\ast=Q/\alpha-\log Z$. Therefore $Q=\alpha\log\pi^\ast+\alpha\log Z$. *Step 2.* Insert this into the objective:

```math
\mathbb E_\pi[Q-\alpha\log\pi]=\alpha\log Z-\alpha\thinspace\mathbb E_\pi\Big[\log\frac{\pi}{\pi^\ast}\Big]=\alpha\log Z-\alpha D_{\mathrm{KL}}(\pi\Vert\pi^\ast).
```

*Step 3.* The KL divergence is never negative, and it is zero only when $\pi=\pi^\ast$. So the maximum is reached at $\pi^\ast$ and equals $\alpha\log Z$. $\square$

*By hand.* Three actions have $Q=(1,\ 0.8,\ -0.5)$. With $\alpha=1$ the exponentials are $2.718$, $2.226$ and $0.607$, with sum $5.550$. The policy is $(0.490,\ 0.401,\ 0.109)$ and the soft value is $\log5.550=1.714$. With $\alpha=0.1$ the policy is $(0.881,\ 0.119,\ 0.000)$ and the value is $1.013$. With $\alpha=0.01$ the first action gets all the probability and the value is $1.000$. On a finite action set the soft value always lies between $\max_aQ$ and $\max_aQ+\alpha\log|\mathcal A|$, where $|\mathcal A|$ is the number of actions.

*A trap with continuous actions.* Suppose $Q=0$ everywhere. On the interval $[-1,1]$ we get $Z=2$, and the best policy is uniform with density $1/2$. On the whole real line $Z$ is infinite: wider and wider uniform policies have more and more entropy, and there is no best one. This is one reason to keep actions in a bounded range.

If a reference policy takes the place of "spread evenly", the same derivation gives a policy proportional to the reference times $\exp(Q/\alpha)$. This is the central formula of RLHF (Chapter 35) and DPO (Chapter 36), and it returns below in offline RL.

**The algorithm.** SAC trains two critics toward

```math
y=r+\gamma(1-d)\Big(\min_iQ_{\phi_i^-}(s',a')-\alpha\log\pi_\theta(a'\mid s')\Big),\qquad a'\sim\pi_\theta(\cdot\mid s').
```

*By hand.* Keep the critics $5.0$ and $4.2$, and let $\log\pi_\theta(a'\mid s')=-1.5$ and $\alpha=0.2$. The entropy term adds $0.2\times1.5=0.3$. The soft value of the next state is $4.5$, and the target is $1+0.9\times4.5=5.05$.

The next action $a'$ is sampled fresh from the *current* actor. It is not read from the replay buffer, and there is no target actor: the randomness of the policy already smooths the target. The actor minimizes

```math
\mathcal{L}(\theta)=\mathbb{E}_{s\sim\mathcal{D},\ \epsilon\sim\mathcal{N}}\Big[\alpha\log\pi_\theta(a_\theta(s,\epsilon)\mid s)-\min_iQ_{\phi_i}\big(s,a_\theta(s,\epsilon)\big)\Big].
```

This is $\alpha$ times the KL divergence to the Boltzmann policy of the critic, apart from a constant. The action is written as $a_\theta(s,\epsilon)=\tanh(\mu_\theta(s)+\sigma_\theta(s)\odot\epsilon)$, where $\epsilon$ is standard Gaussian noise and $\odot$ multiplies coordinate by coordinate. This is the *reparameterization trick* of Chapter 22. The randomness sits in $\epsilon$, so the gradient can pass through the action to the mean and the standard deviation. In PyTorch this is `rsample()`. The function `sample()` cuts the gradient.

**Automatic temperature.** A good $\alpha$ depends on the scale of the rewards. If all rewards double, $\alpha$ must double too in order to give the same policy. SAC therefore adjusts $\alpha$ to keep the entropy near a target $\bar{\mathcal{H}}$, by minimizing

```math
\mathcal{L}(\alpha)=\mathbb{E}_{a\sim\pi}\big[-\alpha\big(\log\pi(a\mid s)+\bar{\mathcal{H}}\big)\big].
```

The policy is held fixed in this step. The common choice is minus the number of action dimensions.

*By hand.* One action dimension, so $\bar{\mathcal H}=-1$. Suppose the average of $\log\pi$ is $1.8$. The entropy is $-1.8$, which is below the target: the policy is too certain. The derivative of the loss with respect to $\alpha$ is $-(1.8-1)=-0.8$. Gradient descent moves against the derivative, so $\alpha$ increases and the policy is pushed to spread. In code we optimize $\log\alpha$, so that $\alpha$ stays positive.

A negative target looks strange, but the entropy of a continuous variable can be negative. A Gaussian with standard deviation $0.1$ has entropy $\frac12\log(2\pi e\times0.01)=-0.88$. A density can be larger than one, and then its logarithm is positive.

### The density of a squashed action

The tanh changes the density of the action, and the SAC losses use $\log\pi$, so this must be done correctly. Let $u$ be the Gaussian sample before the tanh. Let the executed action be $a=b+c\tanh u$, with centre $b$ and half-range $c>0$.

A short interval of $u$ and its image in $a$ contain the same probability. The image is wider or narrower by the factor $da/du=c(1-\tanh^2u)$. The density is probability divided by width, so it is divided by this factor:

```math
\log p_A(a)=\log p_U(u)-\log c-\log(1-\tanh^2u).
```

With several independent coordinates we add the terms over the coordinates.

*By hand.* Take $b=3$, $c=2$ and a standard normal $u$. At $u=0$ the action is 3 and the factor is 2. The density is $0.3989/2=0.1995$. At $u=1$ the action is $4.523$. Here $1-\tanh^2(1)=0.420$, and the log density is $-1.419-0.693+0.868=-1.244$.

Two details are often asked. The term $\log c$ is constant, so it does not change the actor's gradient when $\alpha$ is fixed. It does change the entropy, so the entropy target must refer to the same units of action ([Spinning Up documentation of SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)). Also, the density does not explode at the limits when the variance is fixed. The Gaussian density falls like $e^{-u^2/(2\sigma^2)}$, and the factor $1/(1-\tanh^2u)$ grows only like $e^{2|u|}$. Their product goes to zero.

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

### What goes wrong in practice

Most failures of these methods are programming errors, and interviewers like to ask for them. We group them by the place where they occur.

**In the target.** Taking the larger critic in place of the smaller one brings overestimation back. Letting gradients flow through the target makes the critic chase itself. Forgetting the factor $1-d$ adds a future after the end of the task. The opposite error is as common. If an episode was cut only because of a time limit, the task did not end, so we must still bootstrap from the next state. Libraries therefore separate *terminated* from *truncated*. Polyak averaging has two conventions: in some papers $\tau$ is the weight of the new network, in others the weight of the old one. With $\tau=0.005$ in the wrong convention the target network is almost a copy of the trained one, and it no longer slows anything down.

**In the actor.** A wrong sign in the actor loss makes the policy look for the worst action. A wrong sign of $\alpha$ punishes entropy. `sample()` in place of `rsample()` gives the actor no gradient from the critic. Leaving out the tanh correction gives a wrong entropy. The logarithm of the standard deviation is normally kept in a range such as $[-20,2]$. Without limits it can collapse, so exploration stops, or explode, so all actions land at the two ends of the tanh. The two critics must not share their final layers, or they make the same mistakes and the minimum does nothing.

**In the data.** Observations with very different scales, such as metres and radians per second, should be normalized. The replay buffer must store the action that was executed, in the units that the critic expects. Evaluation is normally done without exploration noise, using the tanh of the mean in SAC. The returned $Q$ of SAC contains future entropy bonuses, so it should not be compared directly with a plain return.

**Reading the curves.** If $Q$ grows far above any return that is possible, suspect overestimation or a missing terminal flag. A reward of at most 1 per step with $\gamma=0.99$ cannot give more than $1/(1-0.99)=100$. If the critic loss explodes, check the reward scale and the learning rate. If the entropy stays far below its target while $\alpha$ grows, the policy is stuck at the limits or the log-density is wrong.

**Learning more from each step.** One can do many gradient updates per environment step. This repeats the same errors on the same data, so it needs a stronger defence, such as five to ten critics with the minimum over a random subset (REDQ, Chapter 152).

### SAC, TD3 or PPO?

| | SAC | TD3 | PPO |
|---|---|---|---|
| Data | old data reused from a buffer | old data reused from a buffer | fresh data from the current policy |
| Policy | random, learns its spread | deterministic, noise added outside | random |
| Strength | few real steps needed, automatic exploration | simple; good when entropy does not help | stable, very parallel, also for discrete actions |
| Weakness | temperature and density details | exploration is set by hand | needs many environment steps |

The deciding question is usually the price of one environment step. On one real robot, a step costs time and wear, so reusing old data matters, and SAC or TD3 is natural. In a simulator that runs thousands of copies on a GPU, steps are almost free, and PPO is often faster on the clock. In RLHF, an "action" is a whole token sequence and the policy is a large language model, so a PPO-type method, or a direct preference method, is used in place of a critic over all possible texts (Chapters 35 and 36).

### Soft policy iteration: why SAC improves

SAC alternates between improving a critic and improving an actor. In a small tabular problem we can do both steps exactly and prove that the result gets better.

**Evaluation.** For a fixed policy define the soft Bellman operator

```math
(T^\pi Q)(s,a)=r(s,a)+\gamma\thinspace\mathbb E_{s'}\thinspace\mathbb E_{a'\sim\pi}\big[Q(s',a')-\alpha\log\pi(a'\mid s')\big].
```

The entropy term does not depend on $Q$. If two functions differ by at most $\delta$ everywhere, their images differ by at most $\gamma\delta$. So $T^\pi$ is a contraction (Chapter 27), and repeating it converges to the soft value of the policy.

**Improvement.** Let $\pi_{\text{new}}$ be the Boltzmann policy of the old soft value $Q_{\text{old}}$. Then the soft value of the new policy is at least the old one, in every state and for every action.

*Proof.* *Step 1.* The Boltzmann policy is the best one for a fixed critic. Hence

```math
\mathbb E_{\pi_{\text{new}}}[Q_{\text{old}}-\alpha\log\pi_{\text{new}}]\ge\mathbb E_{\pi_{\text{old}}}[Q_{\text{old}}-\alpha\log\pi_{\text{old}}]=V_{\text{old}}(s).
```

*Step 2.* Put this inequality into the Bellman equation of the old policy. It says that $Q_{\text{old}}\le T^{\pi_{\text{new}}}Q_{\text{old}}$. *Step 3.* The operator keeps inequalities: a larger input gives a larger output. Applying it again and again gives a rising sequence, and that sequence converges to the soft value of the new policy. So $Q_{\text{old}}\le Q_{\text{new}}$. $\square$

In a finite problem, repeating the two steps converges to the best soft policy. SAC does one small gradient step of each, with samples and neural networks, so the guarantee does not carry over directly.

The laboratory checks both theorems of this section. The first problem has six states, and a scalar action shifts the transition probabilities. The deterministic policy gradient agrees with finite differences to $1.6\times10^{-8}$. The second problem has 8 states and 4 actions with $\alpha=0.5$. The distance to the best soft value is $3.10$ at the start, then $0.0488$, then $1.24\times10^{-5}$, and $5.9\times10^{-13}$ after three rounds.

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

## Offline reinforcement learning

An online agent that overestimates an action will soon try it, see a poor result and correct the estimate. An *offline* agent cannot do that. It receives a fixed dataset $\mathcal D$ of transitions $(s,a,r,s')$, collected earlier by some *behaviour policy* $\mu$, and it never touches the environment again. Medical records, driving logs, recommendation logs and old robot recordings are of this kind. The word *batch RL* means the same.

Be careful with the terms. *Off-policy* means that the data come from another policy than the one we learn. SAC is off-policy, but it keeps collecting new data. *Offline* means that no new data come at all.

### How a critic invents value

Take one stored transition into the state $s'$ with reward 0 and $\gamma=0.9$. Three actions are possible in $s'$. In the data only action A was ever taken there.

| Action in $s'$ | True value | In the data? | Critic's output |
|---|---|---|---|
| A | 2 | yes | 2.1 |
| B | 1 | no | 6.0 |
| C | 0 | no | 0.3 |

The number for B is an accident of the network, because no example ever taught it. Q-learning takes the maximum and writes the target $0+0.9\times6.0=5.4$. The correct value is $0.9\times2=1.8$. The false value now sits in the target of a state-action pair that *is* in the data, and from there it moves backwards to earlier states. No trajectory in the dataset ever earned it.

This is called *extrapolation error*. It is worse than ordinary prediction error, because the maximum looks for the largest mistake. For this reason DQN or SAC often fails when it is trained on a fixed dataset (Fujimoto, Meger and Precup, 2019). The entropy bonus of SAC can make things worse, since it pays the policy for spreading to actions without data.

### What the data cannot tell

Some questions have no answer in the data, for any algorithm. Suppose the old policy always chose A in a certain situation and got reward 1. In one possible world B gives 0. In another world B gives 10. Both worlds produce exactly the same logs. No calculation on these logs can tell them apart.

The condition that excludes this problem is called *coverage*, *support* or *overlap*: every action that the new policy uses must have had a positive probability in the data. It is the *positivity* condition of causal inference (Chapter 96). Offline RL asks a causal question: what would have happened under another policy? In a medical example, if doctors always gave a drug to the sickest patients, the records cannot show how these patients would do without it.

A *shadow deployment*, where the new system runs in the background and its choices are only recorded, shows how often it would choose B and how fast it answers. It still does not show the reward of B.

**Quality and coverage are different.** Data from an expert have high quality, but they show one way of acting and few mistakes. Data from random actions have poor returns, but they show the results of many actions. An algorithm that copies needs quality. An algorithm that estimates values and recombines them can profit from coverage. A good first look at a dataset therefore reports the distribution of returns, the number of different actions in similar states, and whether the data mix several policies.

### First baseline: copy the data

*Behavioural cloning* (BC) trains a policy to predict the action of the data, by maximum likelihood. It ignores rewards. It is a serious baseline: if the data are good, it is hard to beat. *Filtered BC* first keeps only the best trajectories, for example the top 10 percent by return. Always report both next to an offline RL result. If offline RL does not beat filtered BC, the value function added nothing.

The section on imitation learning below studies BC in detail.

### Stay close to the data

The first family of offline methods lets a critic choose, but only among actions that look like the data.

**BCQ** (Fujimoto, Meger and Precup, 2019) trains a generative model of the behaviour policy. In each state it samples a few actions from this model, allows small changes, and takes the candidate with the highest value.

**TD3+BC** (Fujimoto and Gu, 2021) adds one term to the actor of TD3. The actor maximizes

```math
\lambda\thinspace Q(s,\pi(s))-\lVert\pi(s)-a\rVert^2,\qquad\lambda=\frac{2.5}{\text{average of }|Q|\text{ in the batch}}.
```

The first term asks for value, the second for closeness to the action $a$ of the data. The scale factor matters. If the values are about 250, then without $\lambda$ the first term would be huge and the second would be ignored. With it, $\lambda=0.01$ and both terms have a similar size.

*By hand.* The data contain the action 0 in a state. The critic is $Q(a)=-(a-2)^2$ and prefers 2. We maximize $-\lambda(a-2)^2-a^2$. Setting the derivative to zero, $-2\lambda(a-2)-2a=0$, gives $a=2\lambda/(1+\lambda)$. For $\lambda=0.25$ the answer is $0.4$, close to the data. For $\lambda=4$ it is $1.6$, close to the critic.

Such methods depend on a description of the behaviour policy. That can be hard when the data mix ten operators with ten habits. A single Gaussian would then put its centre where nobody acted.

### Lower the values of unknown actions

*Conservative Q-learning* (CQL; Kumar et al., 2020) leaves the policy free and makes the critic careful:

```math
\mathcal{L}=\alpha\thinspace \mathbb{E}_{s\sim\mathcal D}\Big[\log\sum_a\exp Q(s,a)-\mathbb{E}_{a\sim\mathcal{D}}[Q(s,a)]\Big]+\mathcal{L}_{\text{TD}}.
```

$\mathcal L_{\text{TD}}$ is the usual regression loss. The first term behaves like a soft maximum over all actions, so minimizing it pushes high values down. The second term pushes the values of actions in the data up.

*By hand.* A state has two actions with $Q=(1,3)$, and the data contain only the first. The gradient of the log-sum-exp is the softmax, $(0.119,\ 0.881)$. Subtracting the data gives $(0.119-1,\ 0.881)=(-0.881,\ 0.881)$. Gradient descent raises the value of the known action and lowers the value of the unknown one by the same amount. At $Q=(3,1)$ the forces are only $\pm0.119$.

**The exact effect in a table.** The paper also analyses a simpler version. For a policy $\pi$ that we want to evaluate, it replaces the soft maximum by the average under $\pi$. Let $\pi_\beta$ be the behaviour policy and $d(s)$ the share of state $s$ in the data. For one entry $Q(s,a)$ the loss is

```math
\alpha\thinspace d(s)\big(\pi(a\mid s)-\pi_\beta(a\mid s)\big)Q(s,a)+\tfrac12\thinspace d(s)\thinspace\pi_\beta(a\mid s)\big(Q(s,a)-(T^\pi Q_k)(s,a)\big)^2 ,
```

where $T^\pi Q_k$ is the ordinary Bellman target. Setting the derivative to zero and dividing by $d(s)\pi_\beta(a\mid s)$ gives

```math
Q_{k+1}(s,a)=(T^\pi Q_k)(s,a)-\alpha\Big(\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}-1\Big).
```

*By hand.* Let $\pi_\beta=(0.9,0.1)$, $\pi=(0.5,0.5)$ and $\alpha=1$. The ratios are $0.556$ and $5$. The first value is raised by $0.444$, the second is lowered by $4$. Under $\pi$ the average change is $0.5\times0.444-0.5\times4=-1.778$, so the value of the state goes down.

This average has a name. It is minus $\alpha$ times the *chi-squared divergence*,

```math
\chi^2(\pi\Vert\pi_\beta)=\sum_a\frac{(\pi-\pi_\beta)^2}{\pi_\beta}=\sum_a\frac{\pi^2}{\pi_\beta}-1 .
```

The reduction happens again at every later step, so the final value is

```math
\hat V=V^\pi-\alpha\thinspace(I-\gamma P_\pi)^{-1}\chi^2(\pi\Vert\pi_\beta).
```

Here $P_\pi$ is the transition matrix under $\pi$, and the inverse adds up the discounted future (Chapter 27).

*In words:* the learned value is too low by a price for leaving the data. The price is zero if $\pi$ copies the data and grows with the distance.

Two warnings follow. First, "conservative" does not mean that every single number is a lower bound. In the hand example one entry went *up*. The statement is about the average under $\pi$, and with sampling and neural networks it needs further conditions. Second, $\alpha$ is a real choice. A large $\alpha$ gives behavioural cloning, and a small $\alpha$ brings the extrapolation error back.

In the laboratory, a problem with 6 states and 3 actions reaches the formula to $10^{-15}$ with $\alpha=0.1$. For a policy equal to the behaviour the reduction is zero. For a half-greedy mixture (average $\chi^2=1.36$) it lies between $1.65$ and $2.21$. For a 90 percent greedy mixture (average $\chi^2=5.55$) it lies between $5.30$ and $6.88$.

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

### Never ask about an unknown action

*Implicit Q-learning* (IQL; Kostrikov, Nair and Levine, 2022) avoids the problem at its root. It never evaluates the critic at an action that is not in the data. But then how can it find the *best* action of the data?

**Expectiles.** The answer is a regression that leans upward. For a residual $u=Q(s,a)-V(s)$ the loss is

```math
L_2^\tau(u)=|\tau-\mathbf 1[u<0]|\thinspace u^2 .
```

The factor is $\tau$ when $Q$ is above $V$ and $1-\tau$ when it is below. With $\tau=0.9$, being too low costs nine times as much as being too high, so $V$ moves up toward the good actions.

*By hand.* In one state the data contain two equally frequent actions with values 0 and 10. For $\tau=0.5$ the best $V$ is the mean, 5. For $\tau=0.9$ the two forces must balance: $0.9(10-V)=0.1(V-0)$, so $V=9$. For $\tau=0.99$ it is $9.9$. As $\tau$ goes to 1, $V$ approaches 10, the largest value *among the actions in the data*.

**The three steps of IQL.** First, $V$ is fitted to $Q$ with the expectile loss, using data actions. Second, $Q$ is fitted to $r+\gamma V(s')$. No action in $s'$ is needed. Third, a policy is extracted from the data by weighted cloning, as explained next.

Why two functions, and not one expectile directly on $r+\gamma V(s')$? The next state is random. An upper expectile of the target would also lean toward *lucky* next states. $Q$ is fitted with the ordinary squared loss, which averages the luck. Only then does the expectile choose among actions.

**Advantage-weighted regression.** We have $Q$ and $V$ and want a policy. The *advantage* $A(s,a)=Q(s,a)-V(s)$ says how much better an action is than the state's value. We look for a policy with a high advantage that stays near the behaviour policy:

```math
\max_\pi\ \mathbb E_{a\sim\pi}[A(s,a)]-\frac1\beta D_{\mathrm{KL}}(\pi\Vert\mu).
```

This is the problem that we solved for SAC, with the behaviour policy in place of the even spread. The solution is $\pi^\ast(a\mid s)\propto\mu(a\mid s)\exp(\beta A(s,a))$. We cannot sample from $\pi^\ast$, but we have samples from $\mu$: the data. Weighting each data action by the exponential does the same job. So the policy $\pi_\theta$ maximizes

```math
\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\exp(\beta A(s,a))\thinspace\log\pi_\theta(a\mid s)\big].
```

*By hand.* The behaviour policy takes action 1 with probability $0.9$ and action 2 with $0.1$. The advantages are $-0.1$ and $0.9$, and $\beta=3$. The unnormalized values are $0.9e^{-0.3}=0.667$ and $0.1e^{2.7}=1.488$. After division by the sum the new policy is $(0.309,\ 0.691)$. The better action went from 10 to 69 percent, although it was rare.

In code the weights are cut off at a maximum such as 100. With $\beta=3$ an advantage of 2 already gives $e^6=403$, and a single example would control the batch. A very large $\beta$ reduces the number of examples that count, and $\beta=0$ is plain cloning.

IQL can still fail. If the good action is missing in the data, no expectile will find it.

### Use a model, but fear it

A learned model of the environment can produce new transitions from the logs. The danger is the same as before: the policy will go where the model is wrong and too optimistic. **MOPO** (Yu et al., 2020) subtracts a penalty from the model's reward, $\tilde r(s,a)=\hat r(s,a)-\lambda u(s,a)$, where $u$ measures the uncertainty, for example by the disagreement of several models. **MOReL** (Kidambi et al., 2020) sends the agent to a bad final state as soon as it enters an unknown region.

*By hand.* The model promises reward 5 for an action with $u=4$, and reward 3 for an action with $u=0.2$. With $\lambda=1$ the corrected rewards are 1 and $2.8$, and the known action wins.

### Why pessimism is right offline

Online, optimism is a good rule: try what might be good, and learn from it (Chapter 31). Offline the same rule is harmful. The next result shows it in the simplest setting.

**The setting.** A logged bandit has $K$ arms with rewards in $[0,1]$. Arm $a$ was pulled $n_a$ times and has the average $\hat\mu_a$; its true mean is $\mu_a$. Hoeffding's inequality (Chapter 4) and a union bound over the arms say: with probability at least $1-\delta$, *all* true means satisfy $|\hat\mu_a-\mu_a|\le b_a$ with

```math
b_a=\sqrt{\frac{\log(2K/\delta)}{2n_a}} .
```

**The rule.** Choose the arm with the largest *lower confidence bound* (LCB), $\hat a=\arg\max_a(\hat\mu_a-b_a)$.

**The guarantee.** If all intervals hold, the loss compared with the best arm $a^\ast$ is at most $2b_{a^\ast}$.

*Proof.* *Step 1.* The true mean of the chosen arm is at least its lower bound: $\mu_{\hat a}\ge\hat\mu_{\hat a}-b_{\hat a}$. *Step 2.* The chosen arm has the largest lower bound, so $\hat\mu_{\hat a}-b_{\hat a}\ge\hat\mu_{a^\ast}-b_{a^\ast}$. *Step 3.* The average of the best arm is at most $b_{a^\ast}$ below its true mean, so $\hat\mu_{a^\ast}-b_{a^\ast}\ge\mu_{a^\ast}-2b_{a^\ast}$. The three together give $\mu_{\hat a}\ge\mu_{a^\ast}-2b_{a^\ast}$. $\square$

*In words:* only the data about the *best* arm matter. If the old policy used the best arm often, we are safe, whatever we know about the others. The rule "take the highest average" has no such protection, because an arm with four pulls can have a high average by luck. The optimistic rule prefers exactly the arms with few pulls, and offline nothing corrects it.

The laboratory uses 10 arms. The best has mean $0.6$. The table shows the average loss over 2,000 datasets.

| Share of the best arm, size $N$ | Highest average | Optimistic (UCB) | Pessimistic (LCB) | Cloning |
|---|---|---|---|---|
| 0.02, 1,000 | 0.026 | 0.001 | 0.098 | 0.221 |
| 0.10, 1,000 | 0.013 | 0.014 | 0.013 | 0.199 |
| 0.50, 1,000 | 0.014 | 0.122 | 0.000 | 0.000 |
| 0.90, 1,000 | 0.098 | 0.170 | 0.000 | 0.000 |

With good data (last rows), pessimism and cloning lose nothing and the others lose a lot. In the first row the optimistic rule wins. That is a property of this construction: the rare arm happens to be the best one. The data cannot tell us that we are in this lucky case. The guarantee $2b_{a^\ast}$ was not broken in any of the 16,000 datasets.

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

**From bandits to many steps.** The same idea works in an MDP. *Pessimistic value iteration* (Jin, Yang and Wang, 2021) subtracts an uncertainty term from every Bellman update. Its loss is bounded by the uncertainty along the paths of the *best* policy. In the theory, "the data cover one good policy" is called *single-policy concentrability*: $\max_{s,a}d^{\pi^\ast}(s,a)/\mu(s,a)$ is finite, where $d^{\pi^\ast}$ is the state-action distribution of the best policy and $\mu$ is that of the data. Fitted Q iteration without pessimism needs much more, namely coverage of *every* policy. Rashidinejad et al. (2021) show that the LCB rule is close to the best possible across kinds of data, and that nearly expert data give a faster rate, $1/N$ and not $1/\sqrt N$. Xie et al. (2021) apply pessimism to whole value functions that fit the data, and not to each state separately.

**A hard limit.** Wang, Foster and Kakade (2020) prove a negative result. Even if the values of all policies are linear in known features, and the data cover all feature directions, evaluating a policy can need a number of samples that grows exponentially with the horizon. So the difficulty is not only a lack of good algorithms. The statements about these four papers follow their abstracts.

### Estimating a new policy from old logs

Before we run a new policy, we would like to know its value. *Off-policy evaluation* tries to compute it from the logs. Let $\pi$ be the new policy and $\mu$ the logging policy.

**Importance sampling.** A trajectory $\tau$ with $H$ steps has a probability that contains the policy and the environment. In the ratio the environment cancels:

```math
W(\tau)=\frac{p_\pi(\tau)}{p_\mu(\tau)}=\prod_{t=0}^{H-1}\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)},\qquad\mathbb{E}_\mu[W R]=\mathbb{E}_\pi[R].
```

$R$ is the return of the trajectory. A trajectory that the new policy likes more gets a larger weight. We need the probabilities of the logging policy, and we need coverage.

*By hand.* The logging policy picks each of two actions with probability $0.5$. The new policy prefers the first with $0.9$. A trajectory takes action 1 and then action 2, with rewards 1 and 2. The ratios are $0.9/0.5=1.8$ and $0.1/0.5=0.2$. The weight is $0.36$, and the contribution is $0.36\times3=1.08$.

**The problem is the variance.** One ratio has the average $0.5\times1.8+0.5\times0.2=1$. Its average square is $0.5\times3.24+0.5\times0.04=1.64$. For independent steps the average square of the product is $1.64^H$. For $H=20$ this is about $19{,}800$. The estimate is correct on average, but nearly all weights are close to zero and a few are enormous.

**Repairs.** *Per-decision* importance sampling gives each reward only the ratios up to its own time. In the example: $1.8\times1+0.36\times2=2.52$. A later action cannot change an earlier reward, so the later ratios only add noise. *Self-normalized* importance sampling divides by the sum of the weights in place of the number of trajectories; it is more stable and slightly biased. *Clipping* the weights also trades variance for bias. Report the *effective sample size* $(\sum_iw_i)^2/\sum_iw_i^2$. If 10,000 trajectories have an effective size of 12, the estimate rests on about 12 trajectories.

**Fitted Q evaluation** (FQE) trains a critic for the new policy: it repeatedly regresses $Q(s,a)$ on $r+\gamma Q(s',\pi(s'))$. It has little variance over long horizons, but it extrapolates where the policy leaves the data.

**Doubly robust estimation** joins both. We show it for one step with context $x$. A model $q(x,a)$ predicts the reward, and $v_q(x)=\sum_a\pi(a\mid x)q(x,a)$ is its prediction for the new policy. The estimate starts from the model and repairs it with the logged surprises:

```math
\hat V_{\mathrm{DR}}=\frac1n\sum_i\left[v_q(x_i)+\frac{\pi(a_i\mid x_i)}{\hat\mu(a_i\mid x_i)}\big(r_i-q(x_i,a_i)\big)\right].
```

*By hand.* The logging policy chooses A or B with probability $0.5$, and the new policy always chooses B. The model says $q(\mathrm B)=5$. Four logs contain B with rewards 4, 5 and 3, and A once. The weights are 2 for B and 0 for A. Plain importance sampling gives $2(4+5+3)/4=6$, a value that no B ever reached, because B happened to appear three times and not twice. The doubly robust estimate is $5+2(-1+0-2)/4=3.5$. If the true mean of B is 4, it is closer.

Why "doubly"? If the probabilities $\hat\mu$ are right, the correction removes the error of the model on average. If the model is right, the surprises $r_i-q$ have mean zero, so wrong probabilities do no harm. One of the two is enough. It does not remove the need for coverage, and models fitted on the same data should be used with cross-fitting (Chapter 96). For several steps one must use the sequential version of Jiang and Li (2016). Treating the rows of a trajectory as independent is wrong.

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

**What to do in practice.** Offline estimates rank candidates and find disasters. They rarely replace a test. A usual sequence is offline estimates by two different methods, then a shadow run, then a small online experiment with limits (Chapter 96).

### Where is the bottleneck today?

For some years the question was which conservative loss is best. Recent studies ask what really limits the result. The statements in this subsection follow the abstracts of the papers.

**Policy extraction.** Park et al. (2024) find that the step from values to a policy often matters more than the way the values are learned. A policy that follows the slope of the critic and stays near the data (the TD3+BC idea) often beats advantage-weighted regression. The reason can be seen above: weighted cloning only copies data actions with different weights, and it never uses the slope of $Q$. They also find that a main problem is how the policy behaves in states that the data did not contain.

**The horizon.** Park et al. (2025) use datasets up to a thousand times larger than usual. Many methods stop improving far below the best result, and the length of the horizon is the main cause. Every Bellman step copies the error of the next state, and over hundreds of steps errors add up. Methods that shorten the horizon, among them their method SHARSA, scale again.

**Action chunks.** A natural way to shorten the horizon is to choose several actions at once. A *chunk* is a sequence of $h$ actions that is executed as a whole. In *Q-chunking* ([Li, Zhou and Levine, 2025](https://arxiv.org/abs/2507.07969)) the critic judges the whole chunk:

```math
y=\sum_{i=0}^{h-1}\gamma^ir_{t+i}+\gamma^h\max_{a'_{1:h}}Q(s_{t+h},a'_{1:h}).
```

*By hand.* A chunk of 3 actions earns 1, 0 and 2. With $\gamma=0.9$ and a best next value of 10, the target is $1+0+0.81\times2+0.729\times10=9.91$. One update has moved information over three steps.

Ordinary $n$-step targets (Chapter 27) also do this, but there is a difference. They put the rewards of $n$ old actions into the value $Q(s_t,a_t)$ of the first action only. If today's policy would act differently after the first step, the target is biased. The chunked critic takes all $h$ actions as its input, so the rewards belong to exactly these actions, and the bias disappears.

*How much does it help?* Suppose every update makes an error of size $e$. The errors add up to at most $e/(1-\gamma)$ with single steps and $e/(1-\gamma^h)$ with chunks. For $\gamma=0.99$ the factors are 100 and, with $h=5$, $20.4$. This is an upper bound with the same $e$, and a value over whole chunks may be harder to learn. The price is that the agent does not react inside a chunk. In a changing scene, long chunks are dangerous.

**Flow policies.** Data from people have several modes, so a Gaussian actor is too simple. A flow-matching policy (Chapter 24) can represent them, but its sampler runs many network steps, and sending gradients of $Q$ through all of them is slow and unstable. *Flow Q-learning* (Park, Li and Levine, 2025) keeps the flow model as a description of the data and trains a separate one-step policy, which maximizes $Q$ and stays near the flow model. Chapter 152 continues with this topic.

**From offline to online.** Often offline training is only a start, and the robot may practise afterwards. A conservative critic can then cause a sudden drop: new actions look better than all known ones, because the known ones were pushed too low, and the policy runs away from its good start. *Cal-QL* (Nakamoto et al., 2023) keeps the learned values above the value of a reference policy, which prevents this. *RLPD* (Ball et al., 2023) needs no offline phase. It runs a normal off-policy method online and fills half of each batch from the old data, together with a few design changes such as critic ensembles.

**The link to language models.** Learning from a stored set of preferences, as in DPO, is offline RL with one long action: no new answers are sampled, and the policy is held near a reference (Chapter 36). The same worry applies: the data say little about answers that nobody compared.

## Decision models: acting as sequence prediction

A language model learns to continue a text. A trajectory is also a sequence: state, action, reward, state, action, reward. Can we train a sequence model on many trajectories and let it act by predicting the next action? Models of this kind are often called *decision models*. Nothing in the training looks like RL. There is no Bellman equation and no target network, only supervised prediction. This section explains how such models work, what they can do, and the two situations in which they are wrong even with unlimited data.

### Decision Transformer

The first idea fails: a model that predicts the next action of the data simply copies the average behaviour of the data. *Decision Transformer* ([Chen et al., 2021](https://arxiv.org/abs/2106.01345)) adds one input. Before each state it writes the *return-to-go*, the sum of the rewards from this step to the end:

```math
\hat R_t=\sum_{k=t}^{T}r_k ,\qquad\text{sequence: }\hat R_1,s_1,a_1,\ \hat R_2,s_2,a_2,\ \ldots
```

*By hand.* An episode has the rewards 1, 0, 2. The returns-to-go are 3, 2, 2. The model learns: "in this state, when 3 more points followed, the action was $a_1$."

At test time we do not know the future, so we *ask* for it. We write a high number, say 3, and let the model predict the action. After receiving reward 1 we write $3-1=2$ before the next state, and so on. A causal Transformer (Chapter 16) processes the last $K$ steps, with one embedding for each kind of token. The loss is cross-entropy for discrete actions or squared error for continuous ones.

This general recipe is *return-conditioned supervised learning* (RCSL). A plain network that receives the state and the desired return is the simplest member. The method is stable, it needs no pessimism, and it handles long gaps between an action and its reward, because attention can look back directly. The authors report results equal to or better than model-free offline RL methods of that time on their Atari, Gym and Key-to-Door tasks.

### Failure 1: luck

*By hand.* In one state there are two actions. "Safe" always pays 5. "Gamble" pays 10 with probability $0.1$ and otherwise 0. The average of "gamble" is 1. The data contain both actions equally often. We ask the model for the return 10. Which examples in the data have return 10? Only lucky gambles. The model answers "gamble" with certainty, and we earn 1 on average in place of 5.

The model made no mistake. It answered a different question. Bayes' rule shows it:

```math
\pi(a\mid s,R)=\frac{\mu(a\mid s)\thinspace P(R\mid s,a)}{\sum_{a'}\mu(a'\mid s)\thinspace P(R\mid s,a')} .
```

*In words:* it tells us which action was *probably taken* when this return was seen. We wanted the action that *produces* the best average. The two agree when the outcome follows from the action with certainty. They can disagree when luck matters. More data do not help.

One repair is to condition on something that luck cannot change, such as an estimate of the *average* return given the action (Paster et al., 2022). Another is to use a learned value function, as the robot example at the end of this section does.

### Failure 2: stitching

*By hand.* The data contain three short episodes. In the first the agent goes from A to B, chooses "down" and gets 0. In the second it goes from C to B, chooses "up" and gets 10. In the third it stops at A and gets 1.

What should it do in A? Clearly go to B and choose "up", for 10 points. But no episode did this. From A the data contain the returns 0 (go) and 1 (stop). A return-conditioned model has never seen the return 10 from A, and its best known choice is "stop". Q-learning finds the answer in two steps: $Q(\mathrm B,\text{up})=10$, and therefore $Q(\mathrm A,\text{go})=\max_aQ(\mathrm B,a)=10$.

Joining the good parts of different trajectories is called *stitching*. The Bellman equation does it by construction, because the value of B does not depend on how one came to B. A sequence model may generalize to it in some cases, but nothing in its loss asks for it.

Brandfonbrener et al. ([2022](https://arxiv.org/abs/2206.01079)) make this precise. They show that return-conditioned learning finds the best policy only under assumptions that are stronger than those needed by dynamic programming, and they give examples where these assumptions are really needed.

The next program uses tables with the exact frequencies, so no failure comes from training. It asks for the return 10 in the luck problem and gets "gamble" with probability $1.00$. In the stitching problem return conditioning stops, and Q-iteration on the same logged actions goes on.

```python
# Two failures of return conditioning: luck, and stitching. Everything is a table, so no training error is involved.
import numpy as np
def t30_return_conditioning():
    r = np.random.default_rng(3010)
    # Luck: "safe" always pays 5; "gamble" pays 10 with probability 0.1 and otherwise 0.
    a = r.integers(0, 2, 20000)                                  # 0 = safe, 1 = gamble
    ret = np.where(a == 0, 5.0, 10.0 * (r.random(a.size) < 0.1))
    p_gamble = lambda R: (a[ret == R] == 1).mean()               # the best possible return-conditioned policy
    q = [ret[a == k].mean() for k in (0, 1)]                     # average reward of each action
    print(f"luck: asked for return 10, P(gamble) = {p_gamble(10.0):.2f}, true mean {10 * 0.1:.1f}; "
          f"the averages {q[0]:.2f} and {q[1]:.2f} choose {['safe', 'gamble'][int(np.argmax(q))]}")
    assert p_gamble(10.0) == 1 and np.argmax(q) == 0
    # Stitching: (state, action, reward, next state); None ends the episode.
    logs = [[("A", "go", 0, "B"), ("B", "down", 0, None)],       # return 0
            [("C", "go", 0, "B"), ("B", "up", 10, None)],        # return 10
            [("A", "stop", 1, None)]]                            # return 1
    seen = {}
    for ep in logs:
        rtg = np.cumsum([x[2] for x in ep][::-1])[::-1]          # return-to-go of every step
        for (s, act, _, _), g in zip(ep, rtg): seen.setdefault(s, {})[act] = int(g)
    best_seen = max(seen["A"], key=seen["A"].get)
    Q = {(s, act): 0.0 for ep in logs for s, act, _, _ in ep}
    for _ in range(3):                                           # Q-iteration that uses logged actions only
        for ep in logs:
            for s, act, rew, s2 in ep:
                Q[s, act] = rew + max([v for (x, _), v in Q.items() if x == s2], default=0.0)
    print("stitching: returns seen from A", seen["A"], "-> choose", best_seen,
          "; Q-iteration from A", {k[1]: v for k, v in Q.items() if k[0] == "A"})
    assert best_seen == "stop" and Q["A", "go"] == 10 and Q["A", "stop"] == 1
t30_return_conditioning()
```

### When is it the right tool?

| | Return conditioning | Value-based offline RL (IQL, CQL) |
|---|---|---|
| Training | supervised, stable | bootstrapping, more settings to tune |
| Random rewards or transitions | can prefer lucky actions | averages over luck |
| Joins parts of trajectories | not by design | yes |
| Long delays, missing state information | natural, uses the history | needs a memory model |
| Best data | contains good complete episodes | mixed data with overlapping states |

A useful sentence for an interview: return conditioning is filtered cloning in one network, with the filter chosen at test time.

### Predicting whole trajectories

*Trajectory Transformer* ([Janner, Li and Levine, 2021](https://arxiv.org/abs/2106.02039)) models states, actions and rewards together, one number after the other. It can therefore imagine futures. For planning it uses beam search (Chapter 33), but keeps the beams with the highest predicted reward in place of the most probable ones.

*Diffuser* ([Janner et al., 2022](https://arxiv.org/abs/2205.09991)) uses a diffusion model (Chapter 24) that removes noise from an entire trajectory at once. The gradient of a predicted return guides the sampling toward good plans. A start and a goal can be fixed like the known pixels of an image that is to be completed. One plans by sampling. The two usual costs are slow sampling and plans that look plausible but violate the real dynamics, so one executes a short part and plans again.

### Learning inside the context

A language model can learn a new task from a few examples in its prompt, without changing its weights (Chapter 33). *In-context reinforcement learning* asks for the same in decision problems. The model sees its own attempts and rewards in the context and should act better in the next attempt. The weights stay fixed.

**Algorithm Distillation** ([Laskin et al., 2022](https://arxiv.org/abs/2210.14215)). Run an ordinary RL algorithm on many tasks and store the *whole learning history*, from the first clumsy episode to the last good one. Train a causal Transformer to predict the next action from this long history. Actions late in a history are better than early ones, so the model can only predict them if it imitates improvement itself. The context must span several episodes. With a single episode there is no improvement to see. The authors report improvement in new tasks without weight updates, with fewer steps than the source algorithm needed.

**Decision-Pretrained Transformer** (DPT; [Lee et al., 2023](https://arxiv.org/abs/2306.14892)). Here the training example is a set of interactions $D$ from a task, a query state, and the *best* action of that task as the label. During training we know the tasks, so we can compute the label.

*What does this model learn?* The label depends on the hidden task. Different tasks can produce the same data $D$. The cross-entropy loss is smallest when the model gives the probability of each action being the best one, given the data. This is a Bayesian posterior.

*By hand.* A bandit has two arms. In half of the tasks arm 1 succeeds with probability $0.8$ and arm 2 with $0.2$. In the other half it is the reverse. We pull arm 1 once and it succeeds. The posterior probability that arm 1 is best is

```math
\frac{0.5\times0.8}{0.5\times0.8+0.5\times0.2}=0.8 .
```

A perfectly trained model prints $0.8$. Now let it choose an arm by *sampling* from this output. It takes arm 1 in 80 percent of the cases and still tries arm 2 sometimes. "Choose each arm with the probability that it is the best" is exactly Thompson sampling (Chapter 31). So a rule for exploration appears, although the training was only supervised. Offline, one takes the most probable action and does not explore.

**Does a trained Transformer really do this?** The statement holds for the ideal minimizer of the loss. A recent study of trained in-context RL models ([Chen et al., 2026](https://arxiv.org/abs/2610.28977)) tests two properties that every exact posterior must have. For example, in a bandit only the counts matter, and the *order* of the past pulls must not change the answer. The authors report that the models violate these properties consistently. So "it does Thompson sampling" is a description of an ideal, not a safe statement about a given network. The limits are also practical: the test tasks must resemble the training tasks, and the history must fit into the context.

**A small experiment.** The next program trains a small network, not a Transformer, on this principle. The tasks are two-armed bandits with random success rates. The input contains the counts of pulls and successes, so the order cannot matter. The label is the better arm. The output is close to the exact posterior: the average gap is $0.013$, the largest $0.113$. After one success of arm 0 it prints $0.68$, and the exact value is $2/3$. Then the weights are frozen, and the network plays 4,000 new bandits for 50 pulls. The *regret* is the average reward lost compared with always using the better arm.

| Rule | Regret after 50 pulls |
|---|---|
| Uniform random | 8.40 ± 0.10 |
| Sample from the network | 2.18 ± 0.03 |
| Exact Thompson sampling | 2.15 ± 0.03 |
| Most probable arm of the network | 1.87 ± 0.06 |

Sampling from the network behaves like Thompson sampling. Always taking the most probable arm was even better on average here, with only two arms and 50 pulls, but its losses vary more between tasks. This is one trained network. The ± gives the standard error over the bandits, not over training runs.

```python
# In-context bandit learning by supervised pretraining: predict the best arm from the history, then freeze the network.
import numpy as np, torch
def t30_in_context_bandit():
    r = np.random.default_rng(3011); torch.manual_seed(0); H = 50
    def features(n, s):                                          # pulls n and successes s of two arms
        return torch.tensor(np.concatenate([n / H, s / H, (s + 1) / (n + 2), 1 / np.sqrt(n + 2)], 1), dtype=torch.float32)
    def tasks(m):                                                # a new pair of success rates for every row
        p = r.random((m, 2)); n = np.stack([r.integers(0, H + 1, m) for _ in range(2)], 1)
        return p, n, r.binomial(n, p)
    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for step in range(3000):
        for group in opt.param_groups: group["lr"] = 3e-3 * (1 - step / 3000)
        p, n, s = tasks(1024); y = torch.tensor(p[:, :1] > p[:, 1:], dtype=torch.float32)      # label: is arm 0 the best one?
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(features(n, s)), y)
        opt.zero_grad(); loss.backward(); opt.step()
    predict = lambda n, s: torch.sigmoid(net(features(n, s))).detach().numpy()[:, 0]
    def posterior(n, s, draws=4000):                             # exact Beta posteriors, compared by sampling
        x = r.beta(s[:, :1] + 1, n[:, :1] - s[:, :1] + 1, (len(n), draws)); y = r.beta(s[:, 1:] + 1, n[:, 1:] - s[:, 1:] + 1, (len(n), draws))
        return (x > y).mean(1)
    _, n, s = tasks(400); gap = np.abs(predict(n, s) - posterior(n, s)); print(f"network against exact posterior: mean gap {gap.mean():.3f}, largest {gap.max():.3f}")
    n1, s1 = np.array([[1, 0], [1, 0]]), np.array([[1, 0], [0, 0]])
    print("after one success / one failure of arm 0:", predict(n1, s1).round(2), "exact 0.67 0.33")
    m = 4000; p = r.random((m, 2)); out = {}                     # new tasks, weights frozen
    for rule in ("uniform", "greedy on the network", "sample from the network", "exact Thompson"):
        n, s, reg = np.zeros((m, 2), int), np.zeros((m, 2), int), np.zeros(m)
        for t in range(H):
            if rule == "uniform": a = r.integers(0, 2, m)
            elif rule == "exact Thompson": a = r.beta(s + 1, n - s + 1).argmax(1)
            else:
                q = predict(n, s); a = np.where((q > 0.5) if rule[0] == "g" else (r.random(m) < q), 0, 1)
            i = np.arange(m); reg += p.max(1) - p[i, a]; n[i, a] += 1; s[i, a] += r.random(m) < p[i, a]
        out[rule] = reg.mean(); print(f"  regret after {H} pulls, {rule}: {reg.mean():.2f} +- {reg.std() / np.sqrt(m):.2f}")
    assert gap.mean() < 0.03 and out["sample from the network"] < 0.5 * out["uniform"]
t30_in_context_bandit()
```

### Generalist policies

If acting is sequence prediction, one network can learn many tasks. **Gato** ([Reed et al., 2022](https://arxiv.org/abs/2205.06175)) turns images, text, joint angles and button presses into tokens and trains one Transformer on all of them. The same weights play Atari games, describe images, chat, and move a real robot arm. The training is supervised copying of good demonstrations. **Multi-Game Decision Transformer** ([Lee et al., 2022](https://arxiv.org/abs/2205.15241)) trains one model offline on up to 46 Atari games. The authors report performance close to human level, better results for larger models, and fast adaptation to new games.

*Vision-language-action models* carry this idea to robots: they begin from a pretrained vision-language model, so they know objects and words before they see a robot (Chapter 94).

**Adding values again.** A current robot system shows how the ideas of this chapter meet. **π\*0.6** ([Physical Intelligence, 2025](https://arxiv.org/abs/2511.14759)) learns from demonstrations, from its own attempts and from corrections by people during those attempts. A value function is trained on these data. It judges whether each action made things better than expected. The policy then receives a simple extra input, "good" or "not good", which is a two-valued advantage. At test time one asks for "good". Compare this with the Decision Transformer. The condition is no longer the lucky or unlucky return of a whole episode, but the judgement of a value function about one action. The authors report that on some of the hardest tasks the throughput more than doubles, and that failures fall by about half.

**What to check in such a claim.** Were the test tasks, objects and rooms new, or only the runs? How many real trials were there, and with what uncertainty? How strong was a policy trained only on the task itself? Did more parameters, more data or the RL step bring the gain? A generalist model is attractive when tasks share structure and data per task are few. For one fixed task with a good simulator, a small special policy is often cheaper and faster.

## Imitation learning

Sometimes nobody can write down a good reward, but somebody can show the task. *Imitation learning* uses demonstrations of an *expert*: a human driver, a robot operator, or a slow but strong planner.

### Behavioural cloning and the drift problem

Behavioural cloning (BC) is supervised learning. The states are the inputs and the expert's actions are the labels. No reward and no simulator are needed, so it is the natural first attempt.

Its weakness is that the policy *creates its own inputs*. A classifier of photographs does not influence the next photograph. A driving policy does influence what it sees next. Suppose it steers slightly wrong. The car is now a little to the left, in a position that the careful expert never visited. There the policy has no training data, so its next error is likely to be larger. The car drifts further.

This change between training states and visited states is called *covariate shift*. It explains a favourite interview case: a policy has 98 percent accuracy on held-out expert data and still leaves the road. The held-out data also come from the expert, so they contain no drifted positions. The accuracy is a true number about the wrong states.

### How fast can the error grow?

Let an episode have $H$ steps with a cost between 0 and 1 at each step. Assume that in states drawn from the expert's distribution the learner disagrees with the expert with probability at most $\varepsilon$. We ask how much more the learner pays than the expert (Ross and Bagnell, 2010).

*Step 1. Run both together.* Let learner and expert start in the same state and share the same randomness of the environment. As long as they choose the same actions, they are in the same state.

*Step 2. The chance of having separated.* Before the first disagreement the states are expert states, so each step has a chance of at most $\varepsilon$ to separate them. By the union bound, the probability that this has happened by step $t$ is at most $t\varepsilon$.

*Step 3. The cost afterwards.* After the separation we assume the worst, an extra cost of 1 at each step. The expected extra cost at step $t$ is at most $t\varepsilon$.

*Step 4. Add all steps.*

```math
\sum_{t=1}^{H}t\varepsilon=\varepsilon\frac{H(H+1)}{2}\le\varepsilon H^2 .\qquad\square
```

*Check with numbers:* for $H=100$ and $\varepsilon=0.01$ the sum is $50.5$. If errors did no lasting harm, the cost would be about $\varepsilon H=1$. In the worst case, where one mistake ruins the rest of the episode, the exact number of ruined steps after the mistake is $36.6$ (Exercise 30.4). It is below the bound, because the union bound counts some events twice.

The bound describes the *worst case*. If the environment pulls the learner back, for example a car that centres itself, the errors do not add up like this.

### DAgger: ask the expert where the learner goes

*DAgger* means *dataset aggregation* (Ross, Gordon and Bagnell, 2011). It repairs the cause. First train a policy on expert data. Then let *the learner* act, and record the states it visits. Ask the expert what the right action would have been *in these states*. Add the new pairs to the old data, train again and repeat. Now the training data contain drifted positions together with their corrections.

The theory uses online learning (Chapter 31). If the training procedure has low regret over the rounds, one of the policies has an extra cost of order $u\varepsilon H$ and not $\varepsilon H^2$. The number $u$ says how much one wrong action can cost if the expert takes over afterwards. If a single mistake is fatal, $u$ is as large as $H$ and nothing is gained.

**A small experiment.** A car moves on a line and should stay within one step of the centre. The expert always steers toward the centre. There is some wind, and the learner's own steering slips in 5 percent of the steps. In a position it has never seen, the learner goes straight on. The first table comes from expert driving and knows only the positions $-1$ to $1$. It agrees with the expert in every state of new expert data, accuracy $1.000$. Still it spends $10.9$ of 100 steps outside the lane. After one round of DAgger the labelled positions reach from $-16$ to $16$, and the number falls to $0.7$. A driver who knows every correct answer but has the same slips needs $0.8$, so nothing more can be gained.

```python
# Lane keeping on a line: behaviour cloning never sees the edge of the lane, DAgger does.
import numpy as np
def t30_dagger(T=100, eps=0.05, runs=4000):
    r = np.random.default_rng(3012); expert = lambda x: -np.sign(x).astype(int); W = 30
    def drive(table, slip):                                      # table[x + W] is the steering at position x
        x = np.zeros(runs, int); xs = []
        for _ in range(T):
            xs.append(x); u = table[x + W]
            u = np.where(r.random(runs) < slip, r.integers(-1, 2, runs), u)       # the learner's own mistakes
            x = np.clip(x + u + r.choice([-1, 0, 1], runs, p=[0.1, 0.8, 0.1]), -W, W)
        return np.concatenate(xs)
    full = expert(np.arange(-W, W + 1)); table = np.zeros(2 * W + 1, int)         # unseen positions: steer straight on
    data = drive(full, 0.0); known = set(np.unique(data)); costs = []
    for it in range(5):
        for x in known: table[x + W] = expert(x)                 # retrain on everything labelled so far
        visited = drive(table, eps); costs.append((np.abs(visited) >= 2).mean() * T)
        print(f"round {it}: labelled positions {min(known)}..{max(known)}, steps outside the lane {costs[-1]:.1f} of {T}")
        known |= set(np.unique(visited))                         # the expert labels the positions the learner reached
    ideal = (np.abs(drive(full, eps)) >= 2).mean() * T; print(f"expert table with the same slips: {ideal:.1f}")
    held_out = drive(full, 0.0); t0 = np.zeros(2 * W + 1, int)
    for x in np.unique(data): t0[x + W] = expert(x)
    acc = (t0[held_out + W] == expert(held_out)).mean(); print(f"accuracy of the first table on new expert data: {acc:.3f}")
    assert acc > 0.99 and costs[0] > 4 * costs[-1] and abs(costs[-1] - ideal) < 1
t30_dagger()
```

**The price of DAgger.** Somebody must label states that the learner created. A person finds it hard to give the right steering angle for a video frame without feeling the car. And in the first rounds a poor policy drives. Several variants reduce the problem. In *human-gated* DAgger a person watches, takes over when it gets dangerous, and only these corrections are stored. *DART* (Laskey et al., 2017) adds small noise to the *expert's* controls during the recording, so that the expert shows how to recover. One can also create shifted views artificially: side cameras in a car, with a corrected steering label, do this. If the expert is a planner in a simulator, labels are cheap, and DAgger is very attractive.

### What is known today

The bound $\varepsilon H^2$ is often quoted as "cloning is quadratic". The picture is finer. For small tables of states, Rajaraman et al. (2020) show that the error after $N$ expert episodes is about $\vert S\vert H^2/N$, up to a logarithm, and that asking the expert during the learner's runs does not improve this in the worst case. Foster, Block and Misra (2024) study cloning with the *logarithmic loss* (cross-entropy). If the total payoff is bounded and the policy class contains the expert, the number of demonstrations needed can be independent of the horizon. They also show that online interaction cannot help without further assumptions.

For practice this means the following. Use a likelihood loss and a policy class that can represent the expert. Then plain cloning can be much better than its reputation. Interaction still helps when recovery is possible and the first data do not show it, as in our lane. These two statements about theory follow the abstracts.

### Several correct answers

Half of the experts pass an obstacle on the left ($-1$) and half on the right ($+1$). A network trained with squared error predicts the average: $0$, straight into the obstacle. More data only make this average more exact. The model class is wrong, not the amount of data.

Two different actions can both be right, so the policy must output a *distribution with several peaks*. The usual choices are a mixture of Gaussians, discrete action tokens with cross-entropy, a conditional VAE as in ACT (Zhao et al., 2023), or a diffusion or flow policy (Chi et al., 2023; Chapter 24). A command such as "pass on the left" also helps, because then one answer remains.

**Action chunks.** These policies often predict the next 10 to 100 actions at once. This helps for three reasons. A policy that decides anew at every step may switch between left and right, while a chunk commits to one plan. There are fewer decisions, so there are fewer chances to drift. And pauses of a human operator, which depend on the past, are easier to copy inside a chunk. The price is slower reaction. In practice one executes only the first part of the chunk and then predicts again (Chapter 94).

**Too much input can hurt.** If the network sees its own past actions, it may learn "do what you did before", because an expert's actions change slowly. It then never starts to brake. This is called *causal confusion* or the copycat problem (de Haan, Jayaraman and Levine, 2019). A test is to remove the past actions and compare the closed-loop success, not the validation loss.

### Learning from video without actions

Videos of people show states but no motor commands. One solution is an *inverse dynamics model*, which predicts the action between two observations, $\hat a_t=f(s_t,s_{t+1})$. It is trained on a small set of recordings with known actions. Then it labels the large set of videos, and BC is trained on the result. If the body in the video is different, for example a human hand and a robot gripper, a common representation such as the motion of the object is needed as well.

### Inverse reinforcement learning: what does the expert want?

BC copies *what* the expert does. *Inverse reinforcement learning* (IRL) looks for the *reward* that explains it, and then optimizes this reward. If the road changes, "stay in the lane and be gentle" still makes sense, while copied steering angles do not.

**The answer is not unique.** With the reward zero everywhere, every behaviour is optimal, so it explains any expert. Multiplying a reward by 2 changes no choice. *Potential-based shaping* (Chapter 27) also changes the reward and leaves the optimal policies as they are. Demonstrations alone therefore cannot determine "the" reward. A method must add an assumption.

**Maximum-entropy IRL** (Ziebart et al., 2008) assumes that good trajectories are more likely, but not certain. We take deterministic dynamics and a reward that is linear in known features: $R_w(\tau)=w^\top f(\tau)$, where $f(\tau)$ adds up the features along the trajectory, such as length or number of lane changes. The model is

```math
p_w(\tau)=\frac{\exp(w^\top f(\tau))}{Z(w)},\qquad Z(w)=\sum_{\tau}\exp(w^\top f(\tau)).
```

The average log-likelihood of the demonstrations is $\ell(w)=w^\top\bar f_{\text{data}}-\log Z(w)$, where $`\bar f_{\text{data}}`$ is the average feature vector of the data.

*The gradient.* For $\log Z$ the chain rule gives

```math
\nabla\log Z=\frac{\sum_\tau f(\tau)\exp(w^\top f(\tau))}{Z}=\sum_\tau p_w(\tau)f(\tau)=\mathbb E_{p_w}[f],
\qquad\text{so}\qquad\nabla\ell(w)=\bar f_{\text{data}}-\mathbb E_{p_w}[f] .
```

*In words:* if the experts change lanes less often than the model does, make lane changes less attractive. Learning stops when model and experts have the same average features. The second derivative of $\log Z$ is a covariance matrix, which is never negative, so $\ell$ has no false peaks.

*By hand.* There are two routes. Route 1 has the feature 1, route 2 has 0. Of the experts, 80 percent take route 1. The model takes it with probability $e^w/(e^w+1)$. Setting this to $0.8$ gives $e^w=4$, so $w=\log4=1.386$.

If the environment is random, the probabilities of the transitions enter too, and one uses the soft Bellman equation from the SAC section (maximum *causal* entropy; Ziebart et al., 2010).

The laboratory enumerates all 256 four-step paths on a small grid. From 2,000 demonstrations with the true weights $(1.5,0.5,-1.0)$ it recovers $(1.56,0.60,-1.00)$, and the features match to $10^{-15}$. The difference in the weights is the noise of a finite sample.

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

### GAIL: match the visits

Classical IRL solves a complete RL problem after every change of the reward, which is slow. *Generative adversarial imitation learning* (GAIL; Ho and Ermon, 2016) goes directly to the policy.

The idea uses the *occupancy* of a policy, the discounted share of time that it spends in each state-action pair:

```math
\rho_\pi(s,a)=(1-\gamma)\sum_{t\ge0}\gamma^t P(s_t=s,a_t=a).
```

The value of a policy is $\frac{1}{1-\gamma}\sum_{s,a}\rho_\pi(s,a)r(s,a)$ for *every* reward. So if the learner has the occupancy of the expert, it is equally good whatever the reward was.

GAIL trains a classifier $D(s,a)$, called discriminator, to tell expert pairs from learner pairs. The learner receives a high reward where the classifier takes it for the expert, and improves with an RL method. This is the scheme of a GAN (Chapter 23).

*By hand.* In some pair the expert spends $0.3$ of its time and the learner $0.1$. The best classifier says "expert" with $D=0.3/(0.3+0.1)=0.75$. With the common reward $-\log(1-D)$ the learner receives $\log4=1.386$ there. When both visit it equally, $D=0.5$ and the reward is $0.693$. So the learner is drawn to the places it visits too rarely.

GAIL sees its own states during training, so it does not suffer from drift like BC, and it needs few demonstrations. But it needs many interactions with the environment, and it has the instability of a GAN. Another trap is the sign of the reward. With an always positive reward a learner may refuse to end the episode, and with an always negative one it may end it as fast as possible. *AIRL* (Fu, Luo and Levine, 2018) gives the classifier a special form, so that under some conditions one can also read off a reward that survives a change of the dynamics.

### Which one to use?

| | Needs a reward | Needs interaction | Can beat the expert |
|---|---|---|---|
| Behavioural cloning | no | no | hardly |
| DAgger | no | yes, and an expert who answers | hardly |
| IRL, GAIL | no, learns or replaces it | yes, a lot | sometimes, with the reward learned |
| Offline RL | yes, in the data | no | yes, if the data cover better actions |
| Cloning, then online RL | yes | yes | yes |

As a rule: with data from a good expert, start with BC. With mixed data and rewards, offline RL has something to choose from. The rule has exceptions. Kumar et al. (2022) describe conditions, such as rewards that come only at the end or noisy data over long tasks, in which offline RL is clearly better, and some in which it wins even with expert data alone. So compare both. In robotics the two are usually stacked. A policy is first trained by cloning, then by corrections, and last by RL on the real failures.

## Model-based reinforcement learning

A *model* of the environment answers the question "what happens if I do this?" It predicts the next state and the reward: $\hat P(s'\mid s,a)$ and $\hat R(s,a)$. In a game the rules are the model. For a robot we may use physics, or learn the model from data.

With a model we can try actions in thought, without cost and without danger. Therefore model-based methods often need far fewer real steps. The price is *model bias*. The policy is made perfect for the model, not for the world.

### Learning the model and testing it honestly

For small time steps the next state is almost the old state. A network that predicts $s_{t+1}$ gets a small error by copying its input. It is better to predict the change $\Delta s=s_{t+1}-s_t$, normalized for each dimension. The model must also predict the reward and the *end* of the episode. If it does not know that a fallen robot stops, the imagined robot goes on collecting reward from the floor.

**Small errors add up.** *By hand.* The true motion adds 1 per step. The model adds $1.1$. We start at 2. After one step the model says $3.1$ and the truth is 3, an error of $0.1$. The model continues from its *own* prediction: $4.2$, and after five steps $7.5$ against 7. A test that starts every prediction from the true state would report $0.1$ forever.

Another view: a model that is right with probability $0.99$ at each step is wrong somewhere with probability $1-0.99^5=4.9$ percent in 5 steps and $1-0.99^{100}=63.4$ percent in 100 steps.

So report the error as a function of the number of steps, with the model running on its own outputs. One can also train this way (*multi-step loss*), so that the model learns to correct its own drift. And in the end the question is not the prediction error, but the performance of the controller that uses the model.

### Two kinds of uncertainty

*Aleatoric* uncertainty is randomness in the world, like a gust of wind. More data do not remove it. *Epistemic* uncertainty is our lack of knowledge, and more data do remove it. A model with a predicted mean and variance describes the first kind. For the second kind one usually trains an *ensemble* of about five models with different initializations and looks at their disagreement. PETS (Chua et al., 2018) uses both.

*By hand.* Three models predict the means $1.0$, $1.2$ and $0.8$, each with variance $0.5$. The disagreement is the variance of the means, $(0+0.04+0.04)/3=0.027$. The total variance is $0.527$. Here nearly all uncertainty is randomness, and collecting more data at this place would bring little.

**Why it matters: exploitation.** A planner looks for the best predicted result, so it finds the places where the model is too optimistic, just as Q-learning finds the too large values. A *stronger* optimizer can therefore make the real result *worse*. The remedies are the same as in the offline section: subtract a penalty for disagreement, choose a random member of the ensemble for each imagined trajectory, keep imagined trajectories short, and collect new real data where the planner wants to go. An ensemble is no guarantee, because all members can be wrong in the same way.

Disagreement can also be used in the opposite direction. During *exploration* one can reward it, because there the agent will learn something. Together with intrinsic rewards (Chapter 31) this is one answer to sparse rewards.

### Use 1: imagined training data

**Dyna** (Sutton, 1991) makes a simple loop. Take a real step. Update the value function with it. Update the model. Then take several stored states, ask the model for the result of an action, and update the value function with these imagined steps too.

*By hand.* A corridor has the cells A, B and the goal. Entering the goal pays 1, $\gamma=0.9$, and the learning rate is 1. In the first episode the agent walks from A to B to the goal. Q-learning updates A first, when B is still worth 0, so $Q(\mathrm A)=0$. Then $Q(\mathrm B)=1$. Without planning, A must wait for the next episode. With one imagined step from A, the model says "you arrive in B", and $Q(\mathrm A)=0.9$ at once.

**MBPO** (Janner et al., 2019) does this with networks. It takes real states from the replay buffer, starts model trajectories of only a few steps there, and trains SAC on the results.

**Why short trajectories?** Let $\varepsilon_m$ be the error of the model in one step, measured as total variation, and $\varepsilon_\pi$ the difference between the present policy and the policy that collected the data. For complete model trajectories the difference between the return in the model and in the world is bounded by terms of the form $R_{\max}(\varepsilon_m+\varepsilon_\pi)/(1-\gamma)^2$. For $\gamma=0.99$ the factor is 10,000. In short trajectories that start from real states, the model error can only grow over the $k$ imagined steps. The new cost is that real states come from an older policy. A small positive $k$ balances the two. The exact constants are in the paper.

### Use 2: plan at every step

*Model-predictive control* (MPC) does not store a policy. In each state it searches for a good sequence of $H$ actions:

```math
\max_{a_t,\ldots,a_{t+H-1}}\ \mathbb{E}\Big[\sum_{k=0}^{H-1}\gamma^k\hat R(s_{t+k},a_{t+k})+\gamma^HV(s_{t+H})\Big].
```

It executes only the *first* action, looks at the real new state, and plans again. In this way it corrects an error of the model after one step. The *terminal value* $V$ stands for everything beyond the horizon. Without it a planner with a short horizon will not accept a small loss now for a large gain later.

**How to search.** *Random shooting* samples many action sequences and takes the best. The *cross-entropy method* (CEM) improves the samples. It draws sequences from a Gaussian, keeps the best ones, the *elites*, fits a new Gaussian to them, and repeats.

*By hand.* The state is $x=2$ and one action $u$ costs $(x+u)^2$. The samples are $-2,-1,0,1$ with costs $0,1,4,9$. The two elites are $-2$ and $-1$. The new mean is $-1.5$ and the new standard deviation $0.5$. The next samples lie close to the best action $-2$. The deviation must not shrink too fast, so in practice one keeps a minimum.

If the model is differentiable, one can also move the actions along the gradient of the predicted return. This works in many dimensions, but it can stop at a local optimum, the gradients through many steps can explode, and it finds the errors of the model very efficiently. CEM needs no gradient and runs in parallel, but it becomes weak for long sequences with many action dimensions.

**MPC or a learned policy?** MPC adapts at once when the goal or a constraint changes, and constraints can be written explicitly. But it computes at every step, which may be too slow for a robot that needs 1,000 commands per second. A learned policy answers quickly but has to be trained again. One can combine them: let the policy propose the first samples for the planner, or train the policy to copy the planner.

### The case with an exact solution: LQR

If the motion is linear and the cost is quadratic, the best controller can be computed exactly. This is the *linear-quadratic regulator* (LQR), the basic result of control theory and a common interview derivation. Let

```math
x_{t+1}=Ax_t+Bu_t+w_t,\qquad\text{cost}=\sum_{t=0}^{H-1}\big(x_t^\top Qx_t+u_t^\top Ru_t\big)+x_H^\top Qx_H .
```

$x$ is the state, $u$ the control, and $w$ random noise with mean zero and covariance $W$. The matrix $Q$ punishes being away from zero and $R$ punishes strong control. $Q$ has no negative direction and $R$ is positive definite, so the problem always has one best control.

**Claim.** The lowest future cost from state $x$ at time $t$ has the form $V_t(x)=x^\top P_tx+c_t$.

*Step 1. Start at the end.* At time $H$ the cost is $x^\top Qx$, so $P_H=Q$ and $c_H=0$.

*Step 2. One step back.* Assume the form at $t+1$ and write $P$ for $P_{t+1}$. Then

```math
V_t(x)=\min_u\Big[x^\top Qx+u^\top Ru+(Ax+Bu)^\top P(Ax+Bu)+\mathrm{tr}(PW)+c_{t+1}\Big].
```

The noise appears only in $\mathbb E[w^\top Pw]=\mathrm{tr}(PW)$, because terms with a single $w$ have mean zero.

*Step 3. Find the best control.* The derivative with respect to $u$ is $2Ru+2B^\top P(Ax+Bu)$. Setting it to zero gives

```math
u=K_tx,\qquad K_t=-(R+B^\top PB)^{-1}B^\top PA .
```

*Step 4. Insert it.* The equation of Step 3 says $(R+B^\top PB)K_t=-B^\top PA$. With it two terms cancel, and we get the *Riccati recursion*

```math
P_t=Q+A^\top P_{t+1}A+A^\top P_{t+1}BK_t,\qquad c_t=c_{t+1}+\mathrm{tr}(P_{t+1}W).\qquad\square
```

*By hand.* Take all numbers equal to 1: $A=B=Q=R=1$. The recursion is $P_t=1+P-P^2/(1+P)$. From the end backwards: $1,\ 1.5,\ 1.6,\ 1.615,\ldots$ The limit is $1.618$, and the gain is $K=-0.618$: in every step move about 62 percent of the way to zero.

**What to notice.** The controller is linear in the state. The noise covariance $W$ changes the cost but *not* the gain. One can plan as if there were no noise. This is called *certainty equivalence*. It is a special gift of linear motion, quadratic cost and additive noise, and it fails with constraints or with noise that grows with the control. For nonlinear models, *iterative LQR* replaces the model by a linear one around the present trajectory, solves, and repeats.

In the laboratory the recursion gives the cost $11.116997$ for a 30-step problem, the same as a direct minimization over all controls. With noise, 20,000 simulated runs cost $16.03\pm0.04$, and the formula says $16.06$.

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

### World models: imagine in a small space

A camera image has a million numbers, and predicting all of them is wasteful. A *world model* compresses the observations into a small hidden state and predicts there.

**Dreamer** (Hafner et al., 2020) learns a recurrent model with a deterministic part, which remembers, and a random part, which represents what cannot be predicted. It is trained like a VAE over time (Chapter 22): reconstruct the image and the reward, and keep the predicted hidden state close to the one seen afterwards. The actor and the critic are then trained only on imagined hidden trajectories. *DreamerV3* ([Hafner et al., 2023](https://arxiv.org/abs/2301.04104)) uses the same settings for more than 150 tasks and collected diamonds in Minecraft without human data. *Dreamer 4* ([Hafner, Yan and Lillicrap, 2025](https://arxiv.org/abs/2509.24527)) uses a large Transformer trained on recorded videos. The authors report that it reached diamonds from offline data only, by practising inside the world model. Chapter 152 explains the objectives, and Chapter 157 the video models.

**TD-MPC2** (Hansen, Su and Wang, 2024) does not reconstruct images. It learns a hidden state from which rewards and values can be predicted, and plans in it with a sampling method and a terminal value. One network with 317 million parameters was trained on 80 tasks. *JEPA* models also predict representations in place of pixels (Chapter 25).

**What must a model get right?** Clouds moving in the sky do not matter for driving. A model can predict them badly and still lead to the best decision. The *value equivalence* principle (Grimm et al., 2020) says that a model is good enough if it gives the correct value updates for the policies and value functions that we use. A model trained only for this can be a poor simulator and a good planner. The danger is that it leaves out something that becomes important for the next task.

### From simulation to reality

For robots the model is often a physics simulator. The difference to the real machine is called the *sim-to-real gap*: friction, motor delay, contact, camera noise. Three tools are used together. *System identification* measures the real parameters, so that the simulator fits. *Domain randomization* trains on many simulators with different masses, delays and lights, so that the real world looks like one more variation (Tobin et al., 2017). If the range is too narrow, reality lies outside. If it is too wide, the policy becomes slow and careful, because it must work for all of them. *Adaptation* estimates the parameters during the run from the recent history. Finally a small amount of real data is used for fine-tuning.

A helpful test: send the *same* commands to the simulator and the robot and compare the motions. If they already differ, the fault is in the simulator and not in the policy. *Robust control* takes a stricter view and optimizes for the worst parameters in a set, where randomization optimizes the average.

### Tree search: from games to AlphaZero

With discrete actions and a model we can look ahead in a tree. In chess or Go the full tree is far too large. *Monte Carlo tree search* (MCTS) grows only the promising part. One simulation has four phases.

First, *selection*: from the present position go down the known tree, choosing at each node by a rule given below, until a position with an untried move is reached. Second, *expansion*: add this move as a new node. Third, *evaluation*: estimate how good the new position is, by playing random moves to the end or by asking a value network. Fourth, *backup*: go back to the root, add 1 to the visit count $N(s,a)$ of each move on the path, and update its average result $Q(s,a)$. In a game for two players the sign changes at each level, because my win is your loss.

After many simulations the most *visited* move is played. The number of visits is safer than the average, which can be high by luck after two visits.

**The selection rule UCT.** Every node is a bandit problem, so UCT uses the rule UCB1 (Chapter 31): choose the move with the largest

```math
Q(s,a)+c\sqrt{\frac{\ln N(s)}{N(s,a)}} ,
```

where $N(s)$ is the number of visits of the node. *By hand.* A node has 10 visits. Move 1 has the average $0.6$ after 6 visits, and move 2 has $0.5$ after 4 visits. With $c=1$ the scores are $0.6+0.619=1.219$ and $0.5+0.759=1.259$. The search tries move 2, because it knows less about it. Kocsis and Szepesvári (2006) show that the estimate at the root converges to the correct game value when the number of simulations grows.

**AlphaZero** (Silver et al., 2018) asks a network $f_\theta(s)=(p,v)$, which gives a probability for each move and a value for the position. The value replaces the random games. The probabilities direct the search, with the rule *PUCT*:

```math
Q(s,a)+c_{\text{puct}}\thinspace P(s,a)\frac{\sqrt{N(s)}}{1+N(s,a)} .
```

*By hand.* Take the same node with the network probabilities $0.7$ and $0.3$ and the constant 1. The scores are $0.6+0.7\sqrt{10}/7=0.916$ and $0.5+0.3\sqrt{10}/5=0.690$. Now move 1 is chosen. In Go, with about 250 moves, this guidance is essential.

The network learns from its own games. After the search at each move, the visit counts give probabilities $\pi(a)\propto N(s,a)^{1/T}$ with a temperature $T$. The result of the game is $z$, which is $1$, $0$ or $-1$. The loss is

```math
(z-v)^2-\sum_a\pi(a)\log p(a)+c\lVert\theta\rVert^2 .
```

Why does this improve the network? The search has looked ahead, so its probabilities $\pi$ are usually better than the first guess $p$. Search improves the policy, and learning stores the improvement. The next search starts from a better guess. Random noise at the root makes sure that unlikely moves are tried as well.

**MuZero** (Schrittwieser et al., 2020) does not know the rules. It learns three functions: one turns the observation into a hidden state, one takes a hidden state and an action to the next hidden state and a reward, and one gives moves and value. The search runs in the hidden space. The training only asks that rewards, values and search probabilities are predicted correctly some steps ahead, which is the value equivalence idea.

Using more computation at the moment of decision is also the idea behind reasoning and search with language models (Chapter 36).

The laboratory writes UCT with random games for tic-tac-toe and compares it with the exact solution. It finds the forced wins and the necessary blocks.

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

## Temporal abstraction, goals and successor features

This section is about reuse. Can an agent use a skill many times, learn from a failed attempt, or answer a new reward without learning again? Each question has a short exact answer.

### Options: actions that last

"Go to the door" is one decision for a person but hundreds of steps for a robot. An *option* (Sutton, Precup and Singh, 1999) has three parts: the states where it may start, a policy $\pi_o$ that runs while it is active, and a probability $\beta_o(s)$ of ending in each state.

An option lasts a random number $k$ of steps. The Bellman equation for choosing among options must discount by the real duration:

```math
Q(s,o)=\mathbb{E}\Big[\sum_{j=0}^{k-1}\gamma^jr_{t+j}+\gamma^k\max_{o'}Q(s_{t+k},o')\Bigm\vert s_t=s,\ o\Big].
```

A decision process whose steps have different lengths is called a *semi-Markov decision process*. *By hand.* An option takes 3 steps with rewards 0, 0, 1 and ends in a state of value 2. With $\gamma=0.9$ its value is $0.81\times1+0.729\times2=2.268$. The factor $\gamma^k$ stays inside the expectation, because the duration is random.

**Why they help.** Information about value moves back by one whole option per update. In a corridor of 60 cells with a reward at the end, value iteration needs 61 sweeps with single steps and 7 with options of 10 cells, and it finds the same values. Exploration also reaches further with few decisions. The limit: an agent that can only use options is at best as good as the best combination of these options. *Intra-option learning* uses each single step to update all options that would have made it.

**Where do options come from?** They can be written by hand. They can be learned together with their ending rule by policy gradients, as in the *option-critic* (Bacon, Harb and Precup, 2017). Without a cost for switching, learned options often shrink to single steps, or one option does everything. In *goal hierarchies* a high level gives a new subgoal every few steps and a low level is paid for reaching it. *HIRO* (Nachum et al., 2018) works this way. It has to correct old high-level data, because the low level that executed them has changed since. *Eigenoptions* (Machado, Bellemare and Bowling, 2017) use the structure of the transitions to find useful places.

### Goals and hindsight

A *goal-conditioned* agent learns $Q(s,a,g)$ with the goal $g$ as an input. The reward is often 0 at the goal and $-1$ elsewhere. At the beginning the agent never reaches the goal, all rewards are equal, and there is nothing to learn.

*Hindsight experience replay* (HER; Andrychowicz et al., 2017) learns from failure. *By hand.* The robot should push a block to position 5, but it lands at 3. For the goal 5 the reward is $-1$. Now store the same transition again and pretend that the goal had been 3. The reward becomes 0. We have a correct example of how to reach 3. After many such examples the network knows how to reach many positions, and 5 is among them.

This is correct for an off-policy method, because the motion of the block does not depend on what we wanted. Only the reward does, and we can compute it. In the laboratory a string of 7 bits must be turned into a random target by flipping one bit at a time. Without relabelling the agent succeeds in 10 percent of the last 1,000 episodes, and with it in 59 percent.

**The trap is luck.** Suppose an action reaches the neighbour cell only in 30 percent of the attempts. If we take "the cell it reached" as the goal, the action looks successful every time. The goal was chosen *after* seeing the result, so lucky transitions are counted too often. This is the same error as asking a Decision Transformer for a lucky return. In a deterministic environment it does not occur.

### Successor features: separate the world from the reward

Fix a policy. The *successor representation* (Dayan, 1993) counts how often, with discount, each state will be visited in the future:

```math
M=\sum_{t\ge0}\gamma^tP_\pi^t=(I-\gamma P_\pi)^{-1},\qquad V_\pi=Mr .
```

$P_\pi$ is the transition matrix of the policy and $r$ the reward vector. *By hand.* A leads to B, and B stays in B, with $\gamma=0.5$. From A we visit A once and B with total weight $0.5+0.25+\ldots=1$. From B we visit B with weight 2. For the reward 1 in B the values are 1 and 2. For another reward we only multiply again. $M$ can be learned like a value function. From one run of 300,000 steps in a chain of six states, every entry is correct to within $0.06$.

*Successor features* (Barreto et al., 2017) are the version for large problems. Let the reward be linear in features, $r(s,a)=\phi(s,a)^\top w$. The vector $w$ is the task. Define the expected discounted sum of the *features*:

```math
\psi^\pi(s,a)=\mathbb{E}\Big[\sum_{t\ge0}\gamma^t\phi(s_t,a_t)\Bigm\vert s_0=s,a_0=a\Big],\qquad\text{so}\qquad Q^\pi_w(s,a)=\psi^\pi(s,a)^\top w .
```

A sum can be taken before or after the product with $w$, so one $\psi$ gives the value for every task.

**Combining old policies.** For a new task, choose the action that looks best under *any* of the old policies:

```math
\pi(s)=\arg\max_a\max_i\psi^{\pi_i}(s,a)^\top w .
```

This is *generalized policy improvement* (GPI). *By hand.* The features are "apples" and "pears", and the new task is $w=(0.6,0.4)$. For two actions the first old policy has the vectors $(5,0)$ and $(1,2)$, the second has $(0,1)$ and $(1,5)$. The values are $3.0$ and $1.4$, and $0.4$ and $2.6$. The best is $3.0$, so we choose the first action.

**Theorem.** The new policy is at least as good as every old policy, in every state.

*Proof.* Let $\bar Q(s,a)$ be the largest of the old values. *Step 1.* Take an old policy $i$. Its value is the reward plus $\gamma$ times its own value in the next state, $Q_i(s',\pi_i(s'))$. This is at most $\max_{a'}\bar Q(s',a')$. *Step 2.* The new policy chooses exactly this best action, so $Q_i\le T^\pi\bar Q$, where $T^\pi$ is the Bellman operator of the new policy. It holds for all $i$, so $\bar Q\le T^\pi\bar Q$. *Step 3.* $T^\pi$ keeps inequalities. Applying it again and again gives $\bar Q\le T^\pi\bar Q\le(T^\pi)^2\bar Q\le\ldots$, and this converges to the value of the new policy. $\square$

In the laboratory the combined policy has the value $6.52$ for a new task, and the better of the two old ones has $4.81$.

The weak points are the assumption that the reward is linear in the features, and that $\psi$ belongs to one policy. *Forward-backward representations* (Touati and Ollivier, 2021) go further and learn a family of policies from which a good policy for a new reward can be read off. This is called *zero-shot RL*.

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

An agent optimizes the reward we *wrote*, not the one we *meant*. In a boat race game an agent circled to collect bonus points and never finished the race. A cleaning robot that is paid for "no visible dirt" can turn its camera away. A language model can learn that long and flattering answers get high scores.

*Goodhart's law* says: when a measure becomes a target, it stops being a good measure. Stronger optimization makes this worse, because it finds the rare cases where the measure and the intention differ. Useful protections are a penalty for leaving a trusted policy, caution where the reward model is uncertain, a second measure that is not optimized, and people who look at samples. Shaping should be potential-based, so that it does not change the best policy (Chapter 27). Chapter 35 treats reward models for language.

## Choosing a method

| Situation | First choice | Why |
|---|---|---|
| Good demonstrations, no reward | behavioural cloning | simple, no interaction |
| Logs of mixed quality with rewards | IQL or TD3+BC, compared with filtered BC | improves without new data |
| Fast simulator, many parallel copies | PPO | stable, wall-clock time matters more than samples |
| Real robot or slow simulator | SAC or TD3, with demonstrations in the buffer | reuses each sample |
| Discrete actions, replay possible | DQN family (Chapter 28) | the maximum is easy |
| Known or easily learned dynamics, constraints | MPC, LQR | plans, adapts to new goals |
| Exact rules, discrete moves | tree search with a network | looks ahead |
| Many related tasks, little data for each | pretrained generalist policy, then fine-tuning | shares knowledge |
| Fine-tuning a language model | preference methods, PPO or GRPO (Chapters 35 and 36) | on-policy samples are cheap to generate |

The rows can be combined. A model-based method can be off-policy, and cloning can be the start of offline RL, which can be the start of online RL. In an interview, first ask four questions. Can I collect new data, and what does a mistake cost? Is there a reward that I trust? Are the actions discrete or continuous? How expensive is one step?

## Implementation laboratory

The next program collects small checks of the chapter. The soft value for three actions approaches the maximum when the temperature falls. The expectiles move from the mean toward the largest value in the data ($1.06$, $1.75$, $2.85$, $4.85$ for $\tau=0.5$, $0.7$, $0.9$, $0.99$). A critic fitted to actions near the data promises $1.52$ at the action 3, where the true value is $-33.45$. Restricted to supported actions it chooses $0.29$ and is right. Unrecoverable mistakes with probability $0.01$ cost $37.3$ of 100 steps. And MPC with the cross-entropy method brings a small system from $2.0$ to $0.000$.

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

These are short answers of the length that fits a first question in an interview. The longer questions follow below.

**"What are TD3's three changes to DDPG and why?"** Two critics with the smaller target value reduce overestimation. Small noise on the target action averages the value over neighbours, so a narrow false peak has less effect. The actor is updated less often, so that the critic can settle first.

**"Derive the best policy for a reward with an entropy bonus."** For one state we maximize $`\mathbb{E}_\pi[Q-\alpha\log\pi]`$. This equals $\alpha\log Z-\alpha D_{\mathrm{KL}}(\pi\Vert\exp(Q/\alpha)/Z)$ with $Z=\int\exp(Q/\alpha)$. The KL term is smallest, zero, when the two are equal. So $\pi^\ast=\exp(Q/\alpha)/Z$ and the value is $\alpha\log Z$.

**"Why does SAC need the tanh correction and `rsample`?"** The tanh squeezes the axis, so the density changes and the log-probability needs the term $-\sum\log(1-\tanh^2u)$. The actor learns through the sampled action, so the sample must be written as mean plus standard deviation times noise. `rsample` does this and `sample` cuts the gradient.

**"Why does ordinary off-policy RL fail on a fixed dataset?"** The target takes a maximum over actions that the data never contained. Their values are free inventions of the network, the maximum picks the most optimistic one, and no new data correct it.

**"Your cloned policy has 98 percent validation accuracy and crashes. Why?"** The validation states come from the expert. The policy's own small errors lead it to other states, where it has no training data. Evaluate in closed loop. Then add corrections in the visited states (DAgger), recovery data, action chunks or RL fine-tuning.

**"Why does MPC survive an imperfect model?"** It executes one action, observes the real state and plans again. Errors of long predictions are therefore not carried along. A systematic error of the first step remains, and so does exploitation of the model within the horizon.

**"DDPG or TD3 for a new project?"** TD3. It keeps the idea and repairs known weaknesses at little cost. DDPG is useful for learning the idea.

**"What does a Decision Transformer do at test time?"** It receives a desired return, the past and the present state, and predicts the action that followed in the data when this return was reached. After each reward the desired return is reduced by it.

## Hard interview questions with worked answers

For robotics and autonomous driving these topics are the centre of an RL interview: learning from fixed data, copying experts without drift, and using models without being fooled by them. The answers build on the sections above.

**Q1 (math). "Why can the error of behavioural cloning grow with the square of the horizon, and how does DAgger help?"** With an error probability $\epsilon$ per step, the learner has left the expert's path by step $t$ with probability at most $t\epsilon$. If it never recovers, it then pays up to 1 per step. The sum over $T$ steps is about $\epsilon T^2/2$. In the simulation with $\epsilon=0.01$ the cost is $0.54$ for $T=10$ and $10.8$ for $T=50$. Errors without lasting harm would give $0.1$ and $0.5$. DAgger trains on the states that the learner visits, labelled by the expert. If the expert can recover from single mistakes, the cost becomes linear in $T$. A good answer also mentions the practical problem: somebody must label these states, and a weak policy must drive. Alternatives are takeovers by a safety driver, noise during the demonstrations, and artificial shifted views.

**Q2 (depth). "Every demonstration goes left or right around an obstacle. The network trained with squared error drives into it. Why?"** Squared error is smallest at the average of the labels, and the average of left and right is straight ahead. A single Gaussian has the same problem. The output must represent several peaks: a mixture, discrete tokens, a conditional VAE or a diffusion or flow policy. Alternatively, give the missing information as an input, for example a route command. More data do not help, and a deeper network does not help either.

**Q3 (math). "How does implicit Q-learning avoid unknown actions, and what does the expectile do?"** The usual target needs $\max_{a'}Q(s',a')$ and so asks about actions without data. IQL replaces it by $V(s')$. $V$ is fitted to $Q$ only at actions of the data, with a loss that weights positive residuals by $\tau$ and negative ones by $1-\tau$. At $\tau=0.5$ this is the mean. Near 1 it approaches the best action *in the data*. $Q$ is fitted with ordinary squared loss, so random luck of the next state is averaged first. The policy is obtained by cloning with the weights $\exp(\beta(Q-V))$. CQL reaches caution in another way: it does look at unknown actions, but pushes their values down.

**Q4 (statistics). "You want the value of a new policy from logs. Why is importance sampling dangerous for long episodes, and what does doubly robust mean?"** The weight is a product of ratios. If each ratio has mean 1 and variance $v$ and they are independent, the average square of one is $1+v$, so the variance of the product of $T$ ratios is $(1+v)^T-1$. For $v=0.1$ and $T=50$ this is about 116. In the laboratory the middle weight is only $0.08$, and even 200,000 samples estimate the variance as 73 in place of 116, because the rare huge weights are missing. So the estimated error bar is itself too small. Doubly robust estimation begins with a model of the value and uses the weights only for the model's errors. It is right on average if either the probabilities or the model are right. Neither method can say anything about actions that never occur in the logs. After the offline estimate comes a limited online test (Chapter 96).

**Q5 (depth). "How does SAC choose its temperature?"** We ask for an average entropy of at least $\bar{\mathcal H}$, usually minus the number of action dimensions. The temperature $\alpha$ is the multiplier of this condition. It minimizes the average of $\alpha(-\log\pi(a\mid s)-\bar{\mathcal H})$. If the entropy is below the target, the bracket is negative, and $\alpha$ grows; if above, $\alpha$ falls. In code one learns $\log\alpha$, so that $\alpha$ stays positive. The entropy of a continuous density can be negative, so a target of $-6$ is not an error.

**Q6 (depth). "Why does MBPO use short model trajectories?"** Errors add up, because the model continues from its own predictions, and the policy looks for places where the model is too optimistic. Starting from real states and going only a few steps keeps the states realistic and still multiplies the data. The length can grow when the model improves. An ensemble shows where the model is unsure. Test the choice of the length by the real return.

**Q7 (depth). "Why can the reward not be identified from demonstrations?"** Many rewards have the same best behaviour. Zero explains everything, scaling changes nothing, and potential-based shaping leaves the optimal policies as they are. Maximum-entropy IRL adds the assumption that a trajectory with a higher reward is exponentially more likely, and gets a likelihood whose gradient compares average features. GAIL does not look for the reward. It matches the visited state-action pairs. AIRL tries to recover a reward that is valid under other dynamics, and it can do so only under conditions.

**Q8 (depth). "When does a Decision Transformer fail?"** First with luck. Among the episodes with return 10 there may be only lucky gambles, so the model gambles. Second with stitching. If the good first half and the good second half are in different episodes, it has no reason to join them, whereas Bellman updates do. Third, a desired return outside the data is an extrapolation. It is strongest when the data contain complete good episodes and the environment is nearly deterministic. Conditioning on an advantage from a value function repairs much of the luck problem.

**Q9 (breadth). "How do you bring a policy from the simulator to the robot?"** Begin by sending the same commands to both and comparing the motion, for each joint. Identify mass, friction and above all delay. Randomize what remains uncertain, in ranges that contain the measured values. Give the policy a short history, so that it can notice the present parameters. Keep a limited action rate and a safe low-level controller. Then test with increasing risk, and use the first real data for corrections. If success falls, the comparison of motions tells whether dynamics or perception is guilty.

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

**Q10 (math). "Prove that generalized policy improvement is never worse than the policies it combines."** Let $\bar Q=\max_iQ^{\pi_i}$ and let $\pi$ choose the best action of $\bar Q$. For each $i$, $`Q^{\pi_i}(s,a)=r(s,a)+\gamma\thinspace\mathbb{E}_{s'}[Q^{\pi_i}(s',\pi_i(s'))]\le r(s,a)+\gamma\thinspace\mathbb{E}_{s'}[\max_{a'}\bar Q(s',a')]`$. The right side is $(T^\pi\bar Q)(s,a)$. The maximum over $i$ gives $\bar Q\le T^\pi\bar Q$. $T^\pi$ preserves inequalities, and repeated application converges to $Q^\pi$, so $\bar Q\le Q^\pi$. With successor features each $`Q^{\pi_i}_w=\psi^{\pi_i\top}w`$ is known for a new $w$ without learning.

**Q11 (depth). "When is hindsight relabelling correct, and when is it biased?"** The environment does not know the goal, so the same transition is a valid sample for any goal that was chosen without looking at the result. The reward is computed again. If the goal is the state that was reached, the choice depends on the result. In a random environment successful outcomes are then counted too often. The next check has an action that works in 30 percent of the attempts. Among the rows whose goal is "the reached state", the neighbour cell as a goal shows success every time.

**Q12 (design). "All learned options end after one step. What do you do?"** With no cost for switching, ending at every step is never worse for the training objective, since the high level can then choose freely each time. The hierarchy has become a flat policy. Add a small cost for switching or a minimum duration, or define options by subgoals. Then test the real purpose: do the options shorten learning in a *new* task?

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
goal = outcomes.astype(int)            # hindsight goal: the cell that was reached (1 = the neighbour, 0 = the old cell)
rate_all, rate_goal = outcomes.mean(), outcomes[goal == 1].mean()
print(f"Q11 success rate over all attempts {rate_all:.3f}; among rows whose hindsight goal is the neighbour {rate_goal:.3f}")
assert abs(rate_all - p_success) < 0.02 and rate_goal == 1.0
# Q12: switching cost makes a long option preferable when its value is close to that of the best primitive.
v_long, v_prim_per_step, steps, cost = 0.95 * 10, 1.0, 10, 0.1
print("Q12 value of 10 primitives with switching cost:", v_prim_per_step * steps - cost * steps, "vs one 10-step option:", v_long - cost)
```

**Q13 (math). "Why pessimism offline and optimism online?"** Online, a wrong optimistic guess is tried and corrected. Offline it is never corrected. For a logged bandit with intervals of half-width $b_a$, the arm with the best lower bound loses at most $2b_{a^\ast}$. Only the data about the best arm enter. The highest average can belong to a rarely pulled lucky arm, and optimism prefers such arms on purpose. Add the limits: pessimism creates no information, and with poor data it stays near the old policy. There are also negative results in which offline evaluation needs exponentially many samples in the horizon.

**Q14 (math). "What does the penalty of CQL do to the values?"** In a table one update is $Q\leftarrow T^\pi Q-\alpha(\pi/\pi_\beta-1)$. Actions that the new policy uses more than the data are lowered, the others are raised. The average under $\pi$ is minus $\alpha\chi^2(\pi\Vert\pi_\beta)$, and it adds up over the future. So the value of the policy is underestimated by a price for leaving the data. It is not a lower bound for each single action.

**Q15 (math). "Prove the bound $\varepsilon H^2$ for cloning. Is it the whole story?"** Run learner and expert with the same randomness until they first disagree. By step $t$ this has happened with probability at most $t\varepsilon$, and afterwards the extra cost is at most 1 per step. The sum is at most $\varepsilon H^2$. It is reached when no recovery is possible. It is not the whole story. With the logarithmic loss, a suitable policy class and a bounded total payoff, Foster, Block and Misra (2024) obtain a sample requirement that does not depend on the horizon. The square belongs to the worst case and to the 0-1 loss.

**Q16 (math). "Derive LQR and explain certainty equivalence."** Assume that the next cost-to-go is $x^\top Px+c$. Insert $Ax+Bu+w$. The noise gives only $\mathrm{tr}(PW)$. The derivative in $u$ gives $u=-(R+B^\top PB)^{-1}B^\top PAx$. Inserting it gives a quadratic form again, with $Q+A^\top PA-A^\top PB(R+B^\top PB)^{-1}B^\top PA$. The noise covariance is not in the gain, so the best controller is the one without noise. This fails with constraints, nonlinear motion or noise that depends on the control.

**Q17 (depth). "A colleague says that transformers trained on RL histories do Thompson sampling in their context. Do you agree?"** Partly. If the label is the best action of a hidden task, the ideal predictor outputs the posterior probability that each action is best. Sampling from this output is Thompson sampling. This is a statement about the perfect minimizer on the training distribution of tasks. A trained network can differ. I would test it: change the order of the past pulls of a bandit, which must not change the output, compare with the exact posterior in a conjugate case, and measure regret on tasks outside the training range. A 2026 study found consistent violations of such properties. Also, a model trained by Algorithm Distillation copies the improvement of its source algorithm, which need not be Thompson sampling.

**Q18 (depth). "Why learn a value for a chunk of actions and not use an ordinary $n$-step return?"** An $n$-step return gives the first action credit for rewards produced by the *old* policy's next actions. For off-policy data this is biased. A chunk critic takes all $n$ actions as input, so the rewards belong to its input. The value moves back $n$ steps per update without this bias, and the chunk also explores in a consistent direction. The costs are a larger action space for the maximum and no reaction during the chunk. I would compare chunk lengths under disturbances, not only in a quiet simulator.

**Q19 (design). "You have 50 demonstrations, 500 mixed robot logs and two weeks with one robot. What do you do?"** Define success and the test first: fixed starting positions, other positions kept for the end, and a confidence interval. Start from a pretrained policy if one exists for this kind of robot, fine-tune it on the 50 demonstrations, and measure in closed loop. Look at the failures and group them. If the policy drifts, collect takeovers near the failure. If the logs contain rewards or success labels, train a value function on everything and use it to prefer good actions, for example by conditioning on the advantage. Use online RL only for the last difficult part, with limits on force and workspace and an automatic reset. At each stage compare with the previous one on the same starts. With 50 trials and 45 successes the 95 percent interval still runs from about 79 to 96 percent, so small improvements cannot be shown.

**Q20 (debugging). "Offline training looks excellent, the average Q-value is 500, and the best return in the data is 100. What now?"** With non-negative rewards and discounting, no state in the data can be shown to be worth 500 when the largest return is 100. A better policy might exceed 100, but five times is a strong warning of extrapolation. Compare $Q$ at data actions with $Q$ at the policy's actions. Compare $Q$ with the observed discounted returns. Check the end-of-episode flag, since a missing flag also lets values grow. Then increase the constraint, or change to a method that uses only data actions. Do not select the checkpoint by its Q-value.

## Exercises

**Exercise 30.1.** Show that the soft value $V=\alpha\log\sum_a\exp(Q(s,a)/\alpha)$ lies between $\max_aQ$ and $\max_aQ+\alpha\log|\mathcal{A}|$.

*Solution.* Write $m=\max_aQ(s,a)$ and look at the sum $Z=\sum_a\exp(Q(s,a)/\alpha)$.

*Lower bound.* All terms are positive, and one of them is $e^{m/\alpha}$. So $Z\ge e^{m/\alpha}$, and $\alpha\log Z\ge m$.

*Upper bound.* There are $\vert\mathcal A\vert$ terms, and none is larger than $e^{m/\alpha}$. So $Z\le\vert\mathcal A\vert e^{m/\alpha}$, and $\alpha\log Z\le m+\alpha\log\vert\mathcal A\vert$.

*Check with numbers.* For $Q=(1,\ 0.8,\ -0.5)$ and $\alpha=1$ the soft value is $1.714$. It lies between 1 and $1+\log3=2.099$. For $\alpha\to0$ both bounds meet, and the soft value becomes the maximum.

**Exercise 30.2.** With action dimension 6, what target entropy does SAC's default use, and what does $\alpha$ do if the policy's entropy is $-10$?

*Solution.* The usual target is minus the number of action dimensions, so $\bar{\mathcal H}=-6$.

The entropy is $-10$, which is below the target. The policy is too certain. The average of $\log\pi$ is minus the entropy, so it is 10. The loss of the temperature is $-\alpha(\log\pi+\bar{\mathcal H})$, with the average $-\alpha(10-6)=-4\alpha$. Its derivative in $\alpha$ is $-4$. Gradient descent moves against the derivative, so $\alpha$ grows. The entropy bonus becomes more important, and the policy spreads out.

**Exercise 30.3.** Why does the IQL value function with $\tau\to1$ approach the maximum over dataset actions, not over all actions?

*Solution.* The loss of $V(s)$ contains only the numbers $Q(s,a)$ for actions $a$ that occur in the data for this state. Other actions never enter.

With $\tau$ near 1, a value above $V$ pulls up with a weight near 1, and a value below pulls down with a weight near 0. So $V$ rises until almost nothing lies above it, which is the largest value *among the data actions*. For the values 0 and 10 the expectile is $9$ at $\tau=0.9$ and $9.9$ at $\tau=0.99$.

If a better action exists that nobody tried, the method does not know about it. This is a limit, but it is also what makes the method safe from invented values.

**Exercise 30.4.** A learner errs with probability 1% per step on the expert's distribution and, once off-distribution, fails for the rest of a 100-step episode. Estimate the expected number of failed steps, compared with independent errors.

*Solution.* *Independent errors.* Each of the 100 steps fails with probability $0.01$, so on average 1 step fails.

*Errors without recovery.* A step is lost if an error has already happened before it. After $t$ steps the learner is still on the path with probability $0.99^t$, so the next step is lost with probability $1-0.99^t$. Adding over $t=1,\dots,99$:

$\sum_{t=1}^{99}(1-0.99^t)\approx36.6$.

*Comparison.* The same error rate costs 36 times as much when one mistake cannot be repaired. The simple bound $\epsilon T^2/2=50$ is a little higher, because it counts more than one first mistake.

**Exercise 30.5.** Compute the successor representation of a two-state chain that alternates deterministically between the states, with $\gamma=0.5$, and the values for the reward $r=(1,0)$.

*Solution.* *Transition matrix.* State 1 always goes to state 2 and back: $`P=\begin{pmatrix}0&1\cr 1&0\end{pmatrix}`$.

*Follow one start.* From state 1 we are in state 1 at the times 0, 2, 4 and so on. The discounted count is $1+0.25+0.0625+\cdots=1/(1-0.25)=4/3$. State 2 is visited at the times 1, 3, 5: $0.5\times4/3=2/3$. From state 2 the roles are exchanged. So $`M=\begin{pmatrix}4/3&2/3\cr 2/3&4/3\end{pmatrix}`$.

*Values.* The reward is 1 only in state 1, so the value is the first column: $V=Mr=(4/3,\ 2/3)$.

*Check.* The Bellman equation for state 1 is $V_1=1+0.5V_2=1+1/3=4/3$. For state 2 it is $V_2=0+0.5V_1=2/3$.

**Exercise 30.6.** An option moves 10 cells deterministically in a corridor and has reward $\gamma^9$ if it reaches the goal at its last step and 0 otherwise. Write its model $R(s,o)$ and $P(s'\mid s,o)$ for a start state 10 cells from the goal and for one 20 cells away.

*Solution.* *Ten cells away.* The option reaches the goal with its tenth step. The first step has the discount $\gamma^0$, so the tenth has $\gamma^9$, and $R(s,o)=\gamma^9$. The episode is over there. No ordinary state follows, so $P(s'\mid s,o)=0$ for all of them.

*Twenty cells away.* No reward is met on the way: $R(s,o)=0$. The option ends 10 cells further, and what follows is worth $\gamma^{10}$ times its value. So $P(s+10\mid s,o)=\gamma^{10}$, and all other entries are 0.

The numbers $P$ do not add up to 1. This is right: they contain the discount for the duration.

*Check.* Taking the option twice from 20 cells away gives $0+\gamma^{10}\gamma^9=\gamma^{19}$, the reward of the twentieth step.

**Exercise 30.7.** In the bit-flipping task with $n$ bits, what is the probability that a uniformly random policy reaches a random goal within $n$ steps? Use it to explain why the agent without relabelling learns almost nothing at $n=40$.

*Solution.* *One moment.* There are $2^n$ possible goals, all equally likely, and the goal is independent of the random walk. Wherever the walk is, the goal is there with probability $2^{-n}$.

*The whole episode.* The probability that at least one of $n$ moments succeeds is at most the sum of the single probabilities, $n2^{-n}$. For $n=40$ this is $40/2^{40}\approx40/(1.1\times10^{12})=3.6\times10^{-11}$.

*What it means.* Practically no episode ever succeeds. All rewards are $-1$, so the data say nothing about the direction of the goal. With relabelling, every episode contains goals that were reached, and the network sees successes from the first day.

**Exercise 30.8.** Show that in the tabular CQL evaluation update, $\mathbb E_{a\sim\pi}\big[\pi(a\mid s)/\pi_\beta(a\mid s)-1\big]=\chi^2(\pi\Vert\pi_\beta)(s)\ge0$.

*Solution.* Write $\pi_a$ and $\beta_a$ for the two probabilities.

*Step 1.* Multiply out: $\sum_a\pi_a(\pi_a/\beta_a-1)=\sum_a\pi_a^2/\beta_a-1$, because the $\pi_a$ sum to 1.

*Step 2.* Start from the other side: $\sum_a(\pi_a-\beta_a)^2/\beta_a=\sum_a\pi_a^2/\beta_a-2\sum_a\pi_a+\sum_a\beta_a$. The last two sums give $-2+1=-1$. So both expressions are equal.

*Step 3.* A sum of squares divided by positive numbers is not negative. This sum is called the chi-squared divergence.

*Check.* For $\pi=(0.5,0.5)$ and $\beta=(0.9,0.1)$ the first form gives $0.5(-0.444)+0.5\times4=1.778$, and the second $0.16/0.9+0.16/0.1=1.778$.

**Exercise 30.9.** In a logged two-armed bandit, arm 1 (mean 0.6) has 400 pulls and arm 2 (mean 0.5) has 4 pulls. With $\delta=0.1$, what loss does LCB guarantee, and why is the greedy rule risky here?

*Solution.* *Half-widths.* With two arms and $\delta=0.1$ the logarithm is $\log(2\cdot2/0.1)=\log40=3.689$. For arm 1, $b_1=\sqrt{3.689/(2\cdot400)}=0.068$. For arm 2, $b_2=\sqrt{3.689/(2\cdot4)}=0.679$.

*Guarantee.* Arm 1 is the best arm. With probability at least $0.9$ the loss of the lower-bound rule is at most $2b_1=0.136$. In fact the rule almost surely takes arm 1. Rewards are at most 1, so the lower bound of arm 2 is at most $1-0.679=0.321$, while that of arm 1 is near $0.6-0.068=0.532$.

*Greedy rule.* It takes the higher average. If the rewards are 0 or 1, arm 2 has the average $0.75$ or 1 when at least three of the four pulls succeed. At a success rate of $0.5$ this has probability $(4+1)/16=5/16$, about 31 percent. So the greedy rule often chooses the worse arm because of four lucky pulls.

**Exercise 30.10.** Show that the gradient of the maximum-entropy IRL log-likelihood is the difference of feature expectations and that the log-likelihood is concave.

*Solution.* *The function.* For one demonstration, or for the average features $\bar f$ of several, $\ell(w)=w^\top\bar f-\log Z(w)$ with $Z(w)=\sum_\tau e^{w^\top f(\tau)}$.

*Gradient.* By the chain rule $\nabla\log Z=\frac1Z\sum_\tau f(\tau)e^{w^\top f(\tau)}$. The fraction $e^{w^\top f(\tau)}/Z$ is the probability $p_w(\tau)$. So $`\nabla\log Z=\mathbb{E}_{p_w}[f]`$, and $`\nabla\ell=\bar f-\mathbb{E}_{p_w}[f]`$: features of the expert minus features of the model.

*Second derivative.* We need the derivative of $p_w$. From $\log p_w=w^\top f-\log Z$ it is $`\nabla p_w=p_w(f-\mathbb{E}_{p_w}[f])`$. So the derivative of the mean is $`\sum_\tau p_wf(f-\mathbb{E}_{p_w}[f])^\top`$, which is the covariance matrix of $f$.

*Concavity.* A covariance matrix is positive semidefinite, because $v^\top\mathrm{Cov}(f)v$ is the variance of $v^\top f$. The second derivative of $\ell$ is minus this matrix, so $\ell$ is concave. Every local maximum is then a global one.

**Exercise 30.11.** For scalar LQR with $A=1$, $B=1$, $Q=1$, $R=1$ and infinite horizon, find the stationary $P$ and gain $K$.

*Solution.* In the long run the matrix no longer changes from step to step. We set $P$ on both sides:

$P=1+P-\frac{P^2}{1+P}$.

Subtract $P$: $\frac{P^2}{1+P}=1$, so $P^2=1+P$. The solutions are $(1\pm\sqrt5)/2$. A cost is not negative, so $P=(1+\sqrt5)/2=1.618$.

The gain is $K=-P/(1+P)=-1.618/2.618=-0.618$. The state changes by the factor $1-0.618=0.382$ in each step, so the controller is stable.

*Check.* Iterating from $P=1$ gives $1.5$, $1.6$, $1.615$, and then $1.618$.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. Tables of measurements inside an exercise are invented for the exercise. The label "interview topic" marks subjects that public interview guides name, not questions reported from a particular company.

**Exercise 30.12 (easy).** Sort these cases into online on-policy, online off-policy and offline. A: PPO in a simulator. B: SAC on a robot with a replay buffer. C: CQL on driving logs of last year.

*Solution.* A is online and on-policy: PPO collects new data with the present policy and throws them away after a few updates. B is online and off-policy: it uses old data but continues to collect. C is offline: no new data arrive. Every offline method is also off-policy, but not the other way round.

**Exercise 30.13 (easy).** The target critics of TD3 give 7 and 9 for the next action. The reward is 2 and $\gamma=0.9$. Compute the target. What is it if the episode ends with this step? What if it is only stopped by a time limit?

*Solution.* The smaller value counts: $2+0.9\times7=8.3$. At a true end there is no future, so the target is 2. At a time limit the world would have gone on, so we still use $8.3$, with the last state as next state.

**Exercise 30.14 (easy).** An actor is $a=\theta s$ with $\theta=1$, and the critic is $Q(s,a)=-(a-3)^2$. For $s=2$ compute the gradient for $\theta$ and one step with learning rate $0.1$.

*Solution.* The action is 2. The slope of $Q$ in $a$ is $-2(2-3)=2$. The slope of $a$ in $\theta$ is $s=2$. The product is 4, so $\theta=1.4$ and the new action is $2.8$. *Check:* $Q$ rises from $-1$ to $-0.04$.

**Exercise 30.15 (easy, interview topic).** Explain to a product manager why a policy that imitates good drivers with 99 percent accuracy may still be unsafe.

*Solution.* The 99 percent were measured in situations that good drivers get into. The system makes small mistakes and gets into other situations, for example too near the edge. Nobody showed it what to do there. One hour contains thousands of decisions, so even rare mistakes occur. We therefore have to test whole drives, including starts from bad positions, and not single decisions.

**Exercise 30.16 (easy).** An episode has rewards 0, 5, $-1$, 3. Write the returns-to-go. At test time you ask a Decision Transformer for 10 and the first two rewards are 0 and 5. What do you write before the third step?

*Solution.* From the end: 3, 2, 7, 7, so in order 7, 7, 2, 3. At test time: $10-0-5=5$.

**Exercise 30.17 (medium).** In a state "safe" pays 5 with certainty and "risky" pays 10 with probability $0.3$, otherwise 0. The data contain "safe" in 90 percent of the cases. (a) What does an ideal return-conditioned model do when asked for 10? (b) When asked for 5? (c) Which choice has the higher average?

*Solution.* (a) Only "risky" ever gives 10, so it takes "risky" with probability 1. That "safe" is more frequent does not matter. (b) Only "safe" gives 5. (c) "Safe" has the average 5, "risky" has 3. Here asking for *less* gives a better result. The highest return is therefore not always the best request, and the request must be chosen by testing.

**Exercise 30.18 (medium).** Change the "safe" action: it now pays 10 with probability $0.02$ and otherwise 5. The "gamble" pays 10 with probability $0.1$ and otherwise 0. Both are equally frequent. Compute the probability of "gamble" when asked for 10.

*Solution.* Bayes' rule: $0.5\times0.1/(0.5\times0.1+0.5\times0.02)=0.05/0.06=0.833$. The averages are $5.1$ for "safe" and 1 for "gamble". The wrong preference does not need an extreme case.

**Exercise 30.19 (medium).** In one state the data contain actions with the values 1, 2 and 6, equally often. Compute the expectile for $\tau=0.5$ and $\tau=0.9$.

*Solution.* *For* $\tau=0.5$ it is the mean, 3. *For* $\tau=0.9$ assume that $V$ lies between 2 and 6. The upward force is $0.9(6-V)$ and the downward force is $0.1[(V-1)+(V-2)]$. Setting them equal: $5.4-0.9V=0.2V-0.3$, so $V=5.7/1.1=5.18$. *Check:* this lies between 2 and 6, as assumed.

**Exercise 30.20 (medium).** Behaviour probabilities are $(0.5,0.4,0.1)$ and the advantages are $(0,1,2)$. Compute the advantage-weighted policy for $\beta=1$. Which probability results for an action that the data never contain, with advantage 10?

*Solution.* The products are $0.5$, $0.4e=1.087$ and $0.1e^2=0.739$. The sum is $2.326$, so the policy is $(0.215,0.467,0.318)$. An action with behaviour probability 0 keeps probability 0, whatever its advantage. The method cannot leave the data, for good and for bad.

**Exercise 30.21 (medium).** Two-step episodes were logged with probability $0.5$ for each of two actions. The new policy takes "right" with probability $0.8$. Episode 1: right, right, rewards 1 and 1. Episode 2: left, right, rewards 0 and 1. Compute the trajectory-wise and the per-decision estimate.

*Solution.* The ratios are $1.6$ for right and $0.4$ for left. *Trajectory-wise:* the weights are $2.56$ and $0.64$, the returns 2 and 1. The estimate is $(5.12+0.64)/2=2.88$. *Per decision:* episode 1 gives $1.6\times1+2.56\times1=4.16$. Episode 2 gives $0.4\times0+0.64\times1=0.64$. The estimate is $2.40$. *Check:* the largest possible return may be 2 here, and both estimates exceed it. With two episodes this happens easily. The self-normalized estimate is $5.76/3.2=1.8$.

**Exercise 30.22 (medium).** An offline evaluation has the weights 20, 1, 1, 1, 1 for five episodes. Compute the effective sample size and say what you would report.

*Solution.* $(24)^2/(400+4)=576/404=1.43$. The estimate rests on little more than one episode. Report this number next to the estimate, and do not make a decision from it. Collect data closer to the new policy, or test a policy that differs less.

**Exercise 30.23 (medium).** Two identical logs come from two worlds. In both, a doctor gave drug A to all severe cases and drug B to all mild cases. Can you learn from the logs which drug is better for severe cases? What would you need?

*Solution.* No. For severe cases there is no result of B. That mild cases with B recover more often says nothing about it, because they were milder. One needs severe cases with B: a trial, other hospitals with different habits, or a strong assumption from medical knowledge that is stated openly.

**Exercise 30.24 (medium).** A model predicts each step with an additional error of $0.02$ in the position, always in the same direction. A planner must know the position to $0.1$. How many steps can it look ahead? What changes if the error has a random sign?

*Solution.* A constant error adds up to $0.02k$, so $k\le5$. With independent random signs the typical error is $0.02\sqrt k$, and $0.02\sqrt k\le0.1$ gives $k\le25$. A systematic error is therefore much worse than noise of the same size. This holds for motion where an old error is simply kept. In unstable systems old errors are multiplied and grow faster.

**Exercise 30.25 (medium, interview topic).** Successful grasps: old policy 42 of 50, new policy 45 of 50. Your manager wants to announce an improvement. What do you say?

*Solution.* The rates are 84 and 90 percent. The difference is 6 points. Its standard error is $\sqrt{0.84\times0.16/50+0.90\times0.10/50}=0.067$, that is $6.7$ points. A 95 percent interval is about $6\pm13$ points, so it contains zero. The data are compatible with an improvement and with none. Run more trials, with the same starting positions for both policies, which removes part of the noise.

**Exercise 30.26 (hard).** A policy outputs commands at 10 Hz, and the motors need commands at 1,000 Hz. Describe a design, and say what happens if the network needs 150 ms for one answer.

*Solution.* The policy gives target positions, and a simple fast controller follows them at 1,000 Hz with interpolation between the targets. If one answer takes 150 ms, it does not finish within the 100 ms between two targets. Let the network predict a chunk, for example 16 targets, which cover $1.6$ seconds. Compute the next chunk while the present one runs. When it is ready, $0.15$ s have passed, so its first one or two targets are already old and must be skipped. Blend the old and the new chunk to avoid a jump. Safety limits belong in the fast controller, since it is the only part that always reacts.

**Exercise 30.27 (hard).** Prove that the mean of the tabular CQL correction under $\pi$ is never positive, and find when it is zero.

*Solution.* The correction of one entry is $-\alpha(\pi_a/\beta_a-1)$, where $\beta_a$ is the behaviour probability. Its average is $-\alpha(\sum_a\pi_a^2/\beta_a-1)$. By the Cauchy-Schwarz inequality, $1=\big(\sum_a\frac{\pi_a}{\sqrt{\beta_a}}\sqrt{\beta_a}\big)^2\le\sum_a\frac{\pi_a^2}{\beta_a}\cdot\sum_a\beta_a=\sum_a\frac{\pi_a^2}{\beta_a}$. So the average is at most 0. Equality needs $\pi_a/\beta_a$ to be the same for all actions, and since both sum to 1 it needs $\pi=\beta$.

**Exercise 30.28 (hard).** Show that the per-decision importance sampling estimate has the right average.

*Solution.* Look at one reward $r_t$. *Step 1.* With the full weight, its average is $`\mathbb{E}_\mu[\rho_0\cdots\rho_{H-1}r_t]`$, where $\rho_k=\pi(a_k\mid s_k)/\mu(a_k\mid s_k)$. *Step 2.* Fix everything up to the state $s_{H-1}$, for $t< H-1$. The average of the last ratio is $\sum_a\mu(a\mid s)\frac{\pi(a\mid s)}{\mu(a\mid s)}=\sum_a\pi(a\mid s)=1$, and $r_t$ is already fixed. So the last ratio can be removed. *Step 3.* Repeat this back to step $t+1$. What remains is $`\mathbb{E}_\mu[\rho_0\cdots\rho_tr_t]`$. Adding over $t$ gives the claim. Step 2 used that $\mu$ is positive wherever $\pi$ is.

**Exercise 30.29 (hard).** A two-armed bandit task is equally likely to have the success rates $(0.8,0.2)$ or $(0.2,0.8)$. (a) After one success and one failure of arm 1, what does the ideal in-context model print for "arm 1 is best"? (b) After two successes of arm 1? (c) What does it print if the test task has the rates $(0.5,0.6)$ and the history is long?

*Solution.* (a) The likelihoods are $0.8\times0.2$ and $0.2\times0.8$, which are equal, so $0.5$. (b) $0.64/(0.64+0.04)=0.941$. (c) The model knows only two worlds. It compares them with the data. If it pulls arm 1 and sees about as many successes as failures, neither world wins clearly. With arm 2 at 60 percent success, the second world is favoured in the long run, so here it ends at arm 2, which happens to be right. With the rates $(0.6,0.7)$, however, each arm looks like *the good one* whenever it is pulled, and the model can stay with arm 1. Outside the training tasks the posterior has no guarantee.

**Exercise 30.30 (hard).** A critic for chunks of length $h$ makes an error of at most $e$ in each update. Derive the bound $e/(1-\gamma^h)$ for the final error and compute it for $\gamma=0.99$ and $h=1,5,10$.

*Solution.* Let $E$ be the largest error of the values. An update makes the new error $e$ and takes over the old error, multiplied by $\gamma^h$, because the next value stands $h$ steps later. Taking a maximum over chunks does not increase the largest error. In the steady state $E\le e+\gamma^hE$, so $E\le e/(1-\gamma^h)$. The factors are 100, $20.4$ and $10.5$. The bound compares equal $e$. A longer chunk has a larger input, so $e$ itself may grow.

**Exercise 30.31 (hard).** Behaviour is always "go" with reward 1 per step, and stepping off a cliff ends the episode. You train GAIL with the reward $-\log(1-D)$, which is always positive. The learner survives long but does not do the task. Explain this. What happens with the reward $\log D$?

*Solution.* A positive reward at every step pays for being alive, even in states where the classifier is sure that this is not the expert. If the task ends when it is solved, the learner has a reason not to solve it. With $\log D$, which is always negative, each step costs something, so the learner may look for a quick end, even a crash. Repairs are to treat the final state explicitly, with a learned reward for the state after the end, to use episodes of fixed length, or to use $\log D-\log(1-D)$, which takes both signs.

**Exercise 30.32 (hard, coding).** Write functions that compute the critic targets of TD3 and SAC for a batch. Test them with the numbers of this chapter: reward 1, $\gamma=0.9$, next values $4.2$ and $5.0$, temperature $0.2$, log-probability $-1.5$. Include a transition that ends the episode.

*Solution.* Both use the smaller target critic and multiply the future by "not finished". SAC adds the entropy bonus $-\alpha\log\pi$ to the next value: $4.2+0.3=4.5$, and $1+0.9\times4.5=5.05$. TD3 adds clipped noise to the target action and then clips the action again. The end of the episode gives the reward alone, also in SAC, where the bonus must disappear too.

```python
# Critic targets of TD3 and SAC in one function each, with the three classic traps tested.
import torch
def td3_target(r, s2, terminated, actor_t, q1_t, q2_t, gamma, sigma, clip, amax):
    with torch.no_grad():
        a2 = actor_t(s2); noise = (sigma * torch.randn_like(a2)).clamp(-clip, clip)
        a2 = (a2 + noise).clamp(-amax, amax)
        return r + gamma * (1 - terminated) * torch.minimum(q1_t(s2, a2), q2_t(s2, a2))
def sac_target(r, s2, terminated, sample_action, q1_t, q2_t, gamma, alpha):
    with torch.no_grad():
        a2, logp = sample_action(s2)                             # from the current actor, not from a target actor
        return r + gamma * (1 - terminated) * (torch.minimum(q1_t(s2, a2), q2_t(s2, a2)) - alpha * logp)
def t30_targets():
    torch.manual_seed(0); r = torch.tensor([1.0, 1.0]); s2 = torch.zeros(2, 1); end = torch.tensor([0.0, 1.0])
    q1, q2 = (lambda s, a: torch.full((2,), 5.0)), (lambda s, a: torch.full((2,), 4.2))
    y = td3_target(r, s2, end, lambda s: torch.zeros(2, 1), q1, q2, 0.9, 0.2, 0.5, 1.0)
    z = sac_target(r, s2, end, lambda s: (torch.zeros(2, 1), torch.full((2,), -1.5)), q1, q2, 0.9, 0.2)
    print("TD3 targets", y.tolist(), " SAC targets", z.tolist())
    assert torch.allclose(y, torch.tensor([4.78, 1.0])) and torch.allclose(z, torch.tensor([5.05, 1.0]))
    seen = []                                                    # the smoothed action stays inside the allowed range
    td3_target(r, s2, end, lambda s: torch.full((2, 1), 0.95), lambda s, a: (seen.append(a), a[:, 0])[1], q2, 0.9, 5.0, 0.5, 1.0)
    assert seen[0].abs().max() <= 1.0
t30_targets()
```

**Exercise 30.33 (hard, research).** You propose a new offline RL method that beats IQL on six datasets. Which experiments could show that your explanation "it stitches trajectories" is wrong?

*Solution.* First remove the possibility of stitching: a dataset in which no good parts of different trajectories meet. If the gain stays, the explanation is wrong. Second, compare with filtered cloning. If it is equal, selection of good episodes is enough. Third, exchange one component at a time: your values with the policy extraction of IQL, and IQL's values with yours. The gain may come from extraction. Fourth, give both methods the same number of tuning runs and the same network size, and do not tune with online returns unless you report how many online evaluations were used. Fifth, use at least five seeds and new datasets that you did not look at during development. Also report the tasks on which it loses.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import numpy as np
near = lambda x, y, tol=6e-4: np.allclose(x, y, atol=tol, rtol=0)
soft = lambda q, a: a * np.log(np.exp(np.array(q) / a).sum())

# Actor-critic: one step up the slope, TD3 and SAC targets, squashed density.
assert 11 ** 7 == 19487171 and near(0.4 + 0.1 * 2.8 * 1.5, 0.82) and near(-(1.23 - 2) ** 2, -0.593)
assert near(1 + 0.9 * 4.2, 4.78) and near(1 + 0.9 * (4.2 + 0.2 * 1.5), 5.05)
J = 1 - np.tanh(1.0) ** 2; assert near([0.5 * np.log(2 * np.pi) + 0.5, np.log(0.42)], [1.4189, -0.8675])

# Extrapolation, TD3+BC, CQL.
assert near([0.9 * 6, 0.9 * 2, 2.5 / 250], [5.4, 1.8, 0.01]) and near([2 * l / (1 + l) for l in (.25, 1, 4)], [.4, 1, 1.6])
s = np.exp([1, 3.]) / np.exp([1, 3.]).sum(); assert near(s - [1, 0], [-0.8808, 0.8808]) and near(s[::-1] - [1, 0], [-0.1192, 0.1192])
pi, b = np.array([.5, .5]), np.array([.9, .1]); assert near(pi / b - 1, [-0.4444, 4]) and near((pi * (pi / b - 1)).sum(), 1.7778)

# Expectile, advantage weights, model penalty.
ex = lambda x, t: min(np.linspace(min(x), max(x), 100001), key=lambda v: sum((t if q > v else 1 - t) * (q - v) ** 2 for q in x))
assert near([ex([0, 10], t) for t in (.5, .9, .99)], [5, 9, 9.9], 1e-3)
w = b * np.exp(3 * np.array([-.1, .9])); assert near(w, [.6667, 1.4880]) and near(w / w.sum(), [.309, .691]) and near(np.exp(6), 403.4, .1)
assert near([5 - 4, 3 - 0.2], [1, 2.8])

# Off-policy evaluation.
assert near([0.36 * 3, 1.8 + 0.36 * 2, 0.5 * 1.8 ** 2 + 0.5 * 0.2 ** 2], [1.08, 2.52, 1.64]) and near(1.64 ** 20, 19800, 60)
assert near([2 * 12 / 4, 5 + 2 * (-1 + 0 - 2) / 4], [6, 3.5]) and near(1.1 ** 50 - 1, 116.4, .1)

# Chunks, decision models.
assert near([1 + 0.81 * 2 + 0.729 * 10, 1 / (1 - .99 ** 5), 1 / (1 - .99 ** 10)], [9.91, 20.4, 10.46], .01)
assert near([.05 / .06, .4 / .5, .64 / .68], [.833, .8, .941])

# Imitation: bounds, inverse RL with two routes, GAIL reward.
assert near([0.01 * 100 * 101 / 2, sum(1 - .99 ** t for t in range(1, 100))], [50.5, 36.60], .01)
assert near(np.exp(np.log(4)) / (np.exp(np.log(4)) + 1), .8) and near([-np.log(1 - .75), -np.log(.5)], [1.386, .693])

# Models: drift, uncertainty, CEM, Riccati.
assert near([2 + 5 * 1.1, 1 - .99 ** 5, 1 - .99 ** 100, np.var([1, 1.2, .8])], [7.5, .049, .634, .0267])
u = np.array([-2, -1, 0, 1.]); e = u[np.argsort((2 + u) ** 2)[:2]]; assert near([e.mean(), e.std()], [-1.5, .5])
P = [1.0]
for _ in range(30): P.append(1 + P[-1] - P[-1] ** 2 / (1 + P[-1]))
assert near(P[1:4], [1.5, 1.6, 1.6154]) and near([P[-1], -P[-1] / (1 + P[-1])], [1.618, -.618])

# Tree search, options, successor features.
assert near([.6 + np.sqrt(np.log(10) / 6), .5 + np.sqrt(np.log(10) / 4)], [1.2195, 1.2587])
assert near([.6 + .7 * 10 ** .5 / 7, .5 + .3 * 10 ** .5 / 5], [.9162, .6897]) and near(.81 + .729 * 2, 2.268)
M = np.linalg.inv(np.eye(2) - .5 * np.array([[0, 1], [0, 1.]])); assert near(M, [[1, 1], [0, 2]])
assert near(np.array([[5, 0], [1, 2], [0, 1], [1, 5]]) @ [.6, .4], [3, 1.4, .4, 2.6])

# Practice exercises 30.9 to 30.33 and question Q19.
assert near([np.sqrt(np.log(40) / 800), np.sqrt(np.log(40) / 8), 5 / 16, 40 / 2 ** 40 * 1e11], [.0679, .679, .3125, 3.638], 1e-3)
assert near([ex([1, 2, 6], .5), ex([1, 2, 6], .9)], [3, 5.1818], 1e-3)
w = np.array([.5, .4, .1]) * np.exp([0, 1, 2]); assert near(w / w.sum(), [.215, .467, .318])
assert near([(2.56 * 2 + .64) / 2, (1.6 + 2.56 + .64) / 2, 5.76 / 3.2, 24 ** 2 / 404], [2.88, 2.4, 1.8, 1.426])
assert near(np.sqrt(.84 * .16 / 50 + .9 * .1 / 50), .067)
p, n, z = .9, 50, 1.96; c, h = (p + z*z/2/n) / (1 + z*z/n), z * np.sqrt(p*(1-p)/n + z*z/4/n/n) / (1 + z*z/n)
assert near([c - h, c + h], [.786, .957], 1e-3)
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Logged policy support

**Fundamentals.** A logged policy always takes action A in a context. Can its logs by themselves measure the reward for action B in that same context?

**Follow-up.** At a fixed context a behavior policy selects A with probability $1/4$. The target always selects A. A log has rewards 3 and 1 from A and two rewards from B. Compute the ordinary importance-sampling estimate.

### Worked solutions

**Fundamentals.** No. For this context there is not a single result of B. A world in which B always gives 0 and a world in which B always gives 1 would produce exactly the same logs. To learn about B we need cases with B, for example from an experiment, or a well-justified assumption that connects B with the observed actions.

**Follow-up.** The new policy always takes A, and the old one took A with probability $1/4$. So the ratio is $1/(1/4)=4$ for A and $0/(3/4)=0$ for B.

The four weighted rewards are $4\cdot3=12$, $4\cdot1=4$, 0 and 0. The estimate is their sum divided by *all four* rows, $(12+4)/4=4$.

*Why is it larger than every reward?* The average weight should be 1, but here it is $(4+4+0+0)/4=2$, since A came up twice where we expected it once. The self-normalized estimate divides by the sum of the weights: $16/8=2$. This is the ordinary average of the two rewards of A.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) covers SAC, offline RL, imitation, and model-based methods; *Algorithms for Decision Making* ([B07](source:B07)) treats planning, MPC, and imitation; the MIT 6.231 slides ([B18](source:B18)) cover dynamic programming foundations including LQR. Primary sources: Silver et al., "Deterministic policy gradient algorithms" (2014); Lillicrap et al., "DDPG" (2016); Fujimoto, van Hoof, and Meger, "TD3" (2018); Haarnoja et al., "Soft actor-critic" (2018, and "algorithms and applications", 2019); Fujimoto, Meger, and Precup, "BCQ" (2019); Kumar et al., "CQL" (2020); Kostrikov, Nair, and Levine, "IQL" (2022); Fujimoto and Gu, "TD3+BC" (2021); Levine et al., "Offline reinforcement learning: tutorial, review, and perspectives" (2020); Chen et al., "Decision Transformer" (2021); Ross and Bagnell (2010); Ross, Gordon, and Bagnell, "DAgger" (2011); Abbeel and Ng (2004); Ziebart et al. (2008); Ho and Ermon, "GAIL" (2016); Sutton, "Dyna" (1991); Janner et al., "MBPO" (2019); Chua et al., "PETS" (2018); Hafner et al., "Dreamer" (2020, 2023); Schrittwieser et al., "MuZero" (2020); Silver et al., "AlphaZero" (2018). Temporal abstraction, goals and successor features: Sutton, Precup, and Singh, "Between MDPs and semi-MDPs" (AIJ 1999); Bacon, Harb, and Precup, "The option-critic architecture" (AAAI 2017); Nachum et al., "Data-efficient hierarchical reinforcement learning" (HIRO, NeurIPS 2018); Machado, Bellemare, and Bowling, "A Laplacian framework for option discovery" (ICML 2017); Schaul et al., "Universal value function approximators" (ICML 2015); Andrychowicz et al., "Hindsight experience replay" (NeurIPS 2017); Dayan, "Improving generalization for temporal difference learning: the successor representation" (1993); Barreto et al., "Successor features for transfer in reinforcement learning" (NeurIPS 2017); Touati and Ollivier, "Learning one representation to optimize all rewards" (NeurIPS 2021); Stachenfeld, Botvinick, and Gershman, "The hippocampus as a predictive map" (Nature Neuroscience 2017). Theory sections: Silver et al. (2014) for the deterministic policy gradient; Haarnoja et al. (2018) for soft policy iteration; Jin, Yang and Wang, "Is pessimism provably efficient for offline RL?" (2021); Rashidinejad, Zhu, Ma and Jiao, "Bridging offline reinforcement learning and imitation learning: a tale of pessimism" (2021); Xie et al., "Bellman-consistent pessimism" (2021); Wang, Foster and Kakade, "What are the statistical limits of offline RL with linear function approximation?" (2020); Kumar et al. (2020) for CQL's analysis; Ross and Bagnell (2010); Ross, Gordon and Bagnell (2011); Rajaraman et al., "Toward the fundamental limits of imitation learning" (2020); Foster, Block and Misra, "Is behavior cloning all you need? Understanding horizon in imitation learning" (2024); Ziebart et al. (2008, 2010); Abbeel and Ng (2004); Ho and Ermon (2016); Cao, Cohen and Szpruch (2021) and Skalse et al. (2023) on reward identifiability; Dean et al. (2020) and Simchowitz and Foster (2020) on learning LQR; Janner et al. (2019); Grimm et al., "The value equivalence principle" (2020); Park et al. (2024, 2025); Park, Li and Levine, "Flow Q-learning" (2025); Nakamoto et al., "Cal-QL" (2023); Ball et al., "RLPD" (2023); Hafner et al., "DreamerV3" (2023); Hansen, Su and Wang, "TD-MPC2" (2024).

On decision models: Chen et al., [Decision Transformer](https://arxiv.org/abs/2106.01345) (2021); Brandfonbrener et al., [when does return-conditioned supervised learning work](https://arxiv.org/abs/2206.01079) (2022); Janner, Li and Levine, [Trajectory Transformer](https://arxiv.org/abs/2106.02039) (2021); Janner et al., [Diffuser](https://arxiv.org/abs/2205.09991) (2022); Laskin et al., [Algorithm Distillation](https://arxiv.org/abs/2210.14215) (2022); Lee et al., [the Decision-Pretrained Transformer](https://arxiv.org/abs/2306.14892) (2023); [is in-context reinforcement learning a posterior sampler](https://arxiv.org/abs/2610.28977) (2026) and [a survey of in-context reinforcement learning](https://arxiv.org/abs/2607.11906) (2026). On policies for many tasks: Reed et al., [Gato](https://arxiv.org/abs/2205.06175) (2022); Lee et al., [Multi-Game Decision Transformers](https://arxiv.org/abs/2205.15241) (2022); Physical Intelligence, [a robot policy that learns from experience](https://arxiv.org/abs/2511.14759) (2025). On long horizons and world models: Li, Zhou and Levine, [Q-chunking](https://arxiv.org/abs/2507.07969) (2025); [Universal Horizon Models](https://arxiv.org/abs/2605.15603) (2026); Hafner et al., [DreamerV3](https://arxiv.org/abs/2301.04104) (2023) and [Dreamer 4](https://arxiv.org/abs/2509.24527) (2025). On imitation: Laskey et al., [DART](https://arxiv.org/abs/1703.09327) (2017); Fu, Luo and Levine, [AIRL](https://arxiv.org/abs/1710.11248) (2018); de Haan, Jayaraman and Levine, [causal confusion in imitation learning](https://arxiv.org/abs/1905.11979) (2019); Kumar et al., [when to prefer offline reinforcement learning over cloning](https://arxiv.org/abs/2204.05618) (2022); Zhao et al., [action chunking with Transformers](https://arxiv.org/abs/2304.13705) (2023). We used the abstracts of these papers for this section, so read the paper itself before you quote a detail. The papers of 2026 are recent preprints.
