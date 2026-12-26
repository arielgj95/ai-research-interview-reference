# Policy gradients, actor-critic methods, TRPO, and PPO

A policy tells an agent how to choose an action from its current state. For a robot, the action might be a motor torque. For a game agent, it might be one of several moves. For a language model, it is the next token. In policy-gradient methods we train the rule that chooses those actions directly. We let the agent act, look at the rewards, and make the choices that turned out well more likely. The world itself may be a black box. We never need its derivative.

This sounds simple, and the basic formula fits on one line. The difficulties come afterwards. The estimate of the gradient is very noisy, so most of the chapter is about removing noise. And a step that is too large spoils the policy that has to collect the next data, so the other part is about steps of the right size. PPO, the best known method of this family, is a collection of practical answers to these two problems.

**What you should know.** You need derivatives, averages and probabilities, and the idea of stochastic gradient steps. The words of reinforcement learning were introduced in Chapter 27. Here is what we use from there. In a **state** $s$ the agent takes an **action** $a$, gets a **reward** $r$ and lands in the next state $s'$. The **return** is the sum of the rewards from now on, where a reward $k$ steps later is multiplied by $\gamma^k$. The number $\gamma$, between 0 and 1, is the **discount**. A **policy** $\pi(a\mid s)$ gives the probability of each action in each state. The **value** $V^\pi(s)$ is the mean return if we start in $s$ and follow the policy. The **action value** $Q^\pi(s,a)$ is the mean return if we first take $a$ and follow the policy afterwards. The **advantage** $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ says how much better $a$ is than what the policy does on average.

## From one decision to a gradient

### Why change the policy directly?

The methods of Chapters 27 and 28 learn how good the actions are and then take the best one. Why should we do anything else? There are four reasons.

First, taking the best action can be hard. If an action is a list of seven motor torques, "the action with the largest value" is itself a search problem. A policy that outputs the torques does not need this search. Second, a small change of the values can turn the best action into the second best, so the behaviour jumps. If we change probabilities a little, the behaviour changes only a little. Third, sometimes the best behaviour is random. In rock-paper-scissors, whoever plays a fixed move loses. The same happens if two different situations look the same to the agent: then a mixture can be better than any fixed choice. Fourth, a good policy can be much simpler than the values. To balance a stick, it is enough to know in which direction to push. How many seconds the stick will stay up is a harder question.

The price is data. A policy gradient needs actions of the *present* policy. When the policy changes, old experience loses its worth. We will see how far one can stretch it.

### A decision between two streets

Every morning our delivery robot chooses between two streets. The left street brings 5 euros, the right one 3. It does not know this. It chooses left with probability $p$ and gets to know only the reward of the street that it took.

To be able to calculate with derivatives, we do not change $p$ itself, because a step could push it above 1. We use a free number $\theta$, called a **logit**, and set $p=\sigma(\theta)=1/(1+e^{-\theta})$. This S-shaped function turns any number into a probability. We need its slope. With $u=1+e^{-\theta}$ we have $p=1/u$ and $dp/d\theta=e^{-\theta}/u^2=\frac1u\cdot\frac{e^{-\theta}}u=p(1-p)$, because $e^{-\theta}/u=1-1/u$.

What do we want to be large? The mean reward,

```math
J(\theta)=p\cdot5+(1-p)\cdot3=3+2p,\qquad \frac{dJ}{d\theta}=2p(1-p).
```

At $p=0.8$ the slope is $2\cdot0.8\cdot0.2=0.32$. It is positive, so we should increase $\theta$ and go left more often.

This calculation used both rewards. The robot does not have them. It makes one trip and sees one number. Can it still get the slope, at least on average? Look at the derivative again before we put in the numbers: $\frac{dJ}{d\theta}=\frac{dp}{d\theta}\cdot5+\frac{d(1-p)}{d\theta}\cdot3$. This is a sum over both streets. It is not an *average* over trips, because the weights $dp/d\theta$ are not probabilities. But we can make it one. Multiply and divide each term by the probability of its street:

```math
\frac{dJ}{d\theta}=p\cdot\frac{dp/d\theta}{p}\cdot5+(1-p)\cdot\frac{d(1-p)/d\theta}{1-p}\cdot3 .
```

Now the weights are the true probabilities of the streets. So the slope is the mean of the quantity "reward times (derivative of the probability divided by the probability)". For the left street the fraction is $p(1-p)/p=1-p$. For the right street it is $-p(1-p)/(1-p)=-p$. This fraction is called the **score**. It is the derivative of the logarithm of the probability, because $\frac{d}{d\theta}\ln p=\frac1p\frac{dp}{d\theta}$.

So the recipe for one trip is: calculate reward times score. At $p=0.8$ a trip to the left gives $5\cdot0.2=1$. A trip to the right gives $3\cdot(-0.8)=-2.4$. The mean is $0.8\cdot1+0.2\cdot(-2.4)=0.32$. This is exactly the slope, although no single trip shows it. One kind of trip says "+1" and the other "−2.4".

### A comparison removes the noise

Something about this recipe should make you suspicious. After a trip to the *left* it says "more left", and after a trip to the *right* it says "more right", since −2.4 lowers $p$. Every reward is positive, so whatever the robot does is praised. The truth appears only because left is praised a little more, on average over many trips.

A teacher would do better. "You got 5, and usually you get 4.6. Well done." So let us subtract a fixed number $b$, a **baseline**, from the reward before we multiply by the score. Does this spoil the mean? It adds $-b$ times the mean score, and the mean score is $p(1-p)+(1-p)(-p)=0$. So the mean remains right for every $b$. The spread changes a lot. Take $b=4.6$, which is the mean reward at $p=0.8$. A trip to the left gives $0.4\cdot0.2=0.08$, a trip to the right gives $(-1.6)\cdot(-0.8)=1.28$. Both now say "more left". The mean is $0.8\cdot0.08+0.2\cdot1.28=0.32$ as before.

Can we remove the noise completely? We need that both trips give the same number, $(5-b)(1-p)=(3-b)(-p)$. Solving for $b$ gives $b=5(1-p)+3p$, here 3.4. Then both trips give 0.32. Look at this best baseline. It is *not* the mean reward $5p+3(1-p)=4.6$. The weights are exchanged. The rare action has the large score, so an error of the baseline is most expensive there. The best baseline therefore lies near the reward of the rare action. We meet the general formula again below.

```python
# One decision, two streets: the estimate of the gradient with three baselines.
import numpy as np

PAY = np.array([5.0, 3.0])                     # left street, right street

def estimates(theta, baseline, n, rng, noise=0.0):
    """n one-sample estimates of dJ/dtheta for p(left) = sigmoid(theta)."""
    p = 1 / (1 + np.exp(-theta))
    left = rng.random(n) < p
    reward = np.where(left, PAY[0], PAY[1]) + noise * rng.normal(size=n)
    score = np.where(left, 1 - p, -p)          # d log pi(action) / d theta
    return (reward - baseline) * score

rng = np.random.default_rng(0)
theta = np.log(4.0)                            # p(left) = 0.8
for name, b in (("none", 0.0), ("mean reward 4.6", 4.6), ("best 3.4", 3.4)):
    for noise in (0.0, 1.0):
        g = estimates(theta, b, 1_000_000, rng, noise)
        print("baseline %-15s reward noise %.0f: mean %.3f, variance %.3f"
              % (name, noise, g.mean(), g.var()))

# Learning from single trips; the baseline is a running mean of earlier rewards.
def learn(use_baseline, step, trips=200, runs=4000, noise=1.0, seed=1):
    rng = np.random.default_rng(seed)
    theta, mean = np.zeros(runs), np.zeros(runs)
    for t in range(trips):
        b = mean if use_baseline else 0.0
        p = 1 / (1 + np.exp(-theta))
        left = rng.random(runs) < p
        reward = np.where(left, 5.0, 3.0) + noise * rng.normal(size=runs)
        theta = theta + step * (reward - b) * np.where(left, 1 - p, -p)
        mean = mean + (reward - mean) / (t + 1)
    p = 1 / (1 + np.exp(-theta))
    return p.mean(), (p < 0.1).mean()

for step in (0.05, 0.2, 0.8):
    for use in (False, True):
        m, stuck = learn(use, step)
        print("step %.2f, baseline %-5s: mean p(left) %.3f, runs below 0.1: %.1f%%"
              % (step, use, m, 100 * stuck))
```

| baseline at $p=0.8$ | mean of the estimate | variance, fixed rewards | variance, rewards with noise 1 |
|---|---:|---:|---:|
| none | 0.32 | 1.851 | 2.004 |
| mean reward, 4.6 | 0.32 | 0.230 | 0.389 |
| best, 3.4 | 0.32 | 0.000 | 0.159 |

The second half of the program lets 4,000 robots learn from 200 trips each, one step after each trip. With small steps the baseline hardly matters. With the step 0.8, the robots without a baseline choose left with probability 0.849 on average, and 14.8 percent of them have almost given up the better street. The robots with a baseline reach 0.997, and none is stuck. What happened to the others? By chance they went right a few times at the beginning. Each time they were praised with "+3", so right became more likely, so they went there more often, and were praised again. A policy that is almost certain of the wrong street sees no evidence against it. This is the first example of the danger that follows us through the chapter: in reinforcement learning a bad step also spoils the next data.

## The policy-gradient theorem

We now repeat this calculation for a decision process with many steps. The idea stays the same.

### The objective

Let $\theta$ be all parameters of the policy, for example the weights of a neural network, and $\pi_\theta(a\mid s)$ the probability of choosing action $a$ in state $s$. We begin with a fixed number $T$ of actions. The complete record of one run, $\tau=(s_0,a_0,r_1,s_1,\ldots,s_T)$, is called a **trajectory**. How probable is a given trajectory? The first state is drawn from a distribution $\rho_0$. Then the policy draws an action, the environment answers with the next reward and state, whose probability is $P(s',r\mid s,a)$, and so on. Since each step depends only on the present state and action, the probabilities are multiplied:

```math
p_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}
         \pi_\theta(a_t\mid s_t)P(s_{t+1},r_{t+1}\mid s_t,a_t).
```

The discounted return of the whole run is $R(\tau)=\sum_{t=0}^{T-1}\gamma^tr_{t+1}$. The objective is its mean, $J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]$. Notice where $\theta$ appears. It is not in the return of a given trajectory. A trajectory is worth what it is worth. The parameters only change *how often* we see each trajectory.

### The log-derivative trick

Suppose first that there are finitely many trajectories, each with a probability that is differentiable near the current $\theta$. Suppose also that the set of trajectories with positive probability is fixed there. A trajectory outside that set contributes zero to $J$ and has zero derivative, since its probability stays zero. Sum over the remaining trajectories. The sum is finite, so we may differentiate each term. For each of these terms, $p_\theta(\tau)>0$, and the derivative of the logarithm gives $\nabla_\theta p_\theta(\tau)=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)$.

```math
\begin{aligned}
\nabla_\theta J
&=\sum_\tau R(\tau)\nabla_\theta p_\theta(\tau)\\
&=\sum_\tau p_\theta(\tau)R(\tau)\nabla_\theta\log p_\theta(\tau).
\end{aligned}
```

The last line is a mean over trajectories, so we can estimate it by acting. This step is known as the **log-derivative trick**, and the result is a **score-function** estimate.

A softmax over a fixed list of actions gives every action positive probability. With fixed environment dynamics, the set of possible trajectories is then fixed too. For continuous states or actions we use a density over trajectories and replace the sum by an integral. Over a fixed support, a sufficient condition for exchanging the derivative and integral is an integrable function that bounds $\lVert R(\tau)\nabla_\theta p_\theta(\tau)\rVert$ for every $\theta$ in a neighborhood of the current parameters. A bound on the rewards controls $R$ over the finite horizon. The density derivatives must still satisfy the integrable bound.

Now comes the important simplification. The logarithm turns the product $p_\theta(\tau)$ into a sum:

```math
\log p_\theta(\tau)=\log\rho_0(s_0)+\sum_{t=0}^{T-1}\log\pi_\theta(a_t\mid s_t)+\sum_{t=0}^{T-1}\log P(s_{t+1},r_{t+1}\mid s_t,a_t).
```

The first and the last part belong to the world. They do not contain $\theta$, so their derivative is zero. What remains is

```math
\nabla_\theta J=\mathbb E_{\tau\sim p_\theta}
\left[R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
```

This is the REINFORCE estimator (Williams, 1992). In words: play one episode. For each action, ask how the parameters should change to make this action more likely. Add these directions, and multiply the sum by the return. We never took a derivative of the world. We only needed to be able to act in it. The estimate from one episode is **unbiased**, which means that its mean is the true gradient.

The trick is not limited to robots. It works for every random generator whose probabilities we know, and for every judge, even one that gives only a number. A text generator can be trained in this way with $\log D$ as the reward, where $D$ is the opinion of a discriminator network (Chapter 23).

**Quick exercise.** In a one-step problem, action A pays 1 and action B pays 0. The probability of A is $p=1/(1+e^{-u})$ for a policy parameter $u$. At $u=0$, find the exact gradient, and then compute the expectation of the REINFORCE estimate.

**Solution.** The expected reward is $J(u)=p$. Its derivative is $p(1-p)=1/4$ at $u=0$. Sampling A gives return 1 and score $1-p=1/2$. Sampling B gives return zero, hence a zero estimate. Each action occurs with probability $1/2$, so the estimator averages to $(1/2)(1/2)=1/4$.

### Which terms disappear, and why

It is worth looking twice at what vanished, because each vanishing term is a condition that can be violated.

The dynamics vanished because the world does not depend on $\theta$. If we change the *simulator* together with the policy, for example through learned parameters that both share, this is no longer true. The same holds for the reward. If the reward comes from a network that shares weights with the policy, or contains $\log\pi_\theta$ as an entropy bonus does, then $R$ depends on $\theta$, and the product rule gives a second term $\mathbb E[\nabla_\theta R]$. The theorem does not contain it silently. (For the entropy bonus this second term happens to be zero, because $\mathbb E[\nabla\log\pi]=0$. The first term, with the bonus as part of the return, remains.)

One identity makes other terms vanish, and it will be used again and again. At a fixed state, **the mean score is zero**:

```math
\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)=\sum_a\nabla_\theta\pi_\theta(a\mid s)=\nabla_\theta\sum_a\pi_\theta(a\mid s)=\nabla_\theta1=0.
```

The reason is plain. Probabilities always sum to one. If some become larger, others must become smaller by the same amount.

### Variance reduction by causality

REINFORCE multiplies every score by the return of the whole episode. So the action at step 50 is also praised for a reward at step 3. It cannot have caused it. We should expect that such terms contribute only noise, and this is easy to prove. Let $t'< t$. When the action $a_t$ is drawn, the earlier reward $r_{t'+1}$ is already a fixed number. Take the mean over $a_t$ first, with the past held fixed:

```math
\mathbb{E}\big[r_{t'+1}\nabla\log\pi(a_t\mid s_t)\big]=\mathbb{E}\Big[r_{t'+1}\thinspace \underbrace{\mathbb{E}\big[\nabla\log\pi(a_t\mid s_t)\mid s_t,\text{past}\big]}_{=0}\Big]=0.
```

So we may drop all rewards that came before the action. What remains for step $t$ is $\sum_{k\ge t}\gamma^kr_{k+1}$. Pull out the factor $\gamma^t$, and the rest is the return from step $t$ on, the **reward-to-go** $G_t$:

```math
\nabla_\theta J=\mathbb{E}\Big[\sum_{t=0}^{T-1}\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace G_t\Big],\qquad G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}.
```

The mean is the same as before. The variance is usually much smaller. "Usually" is the right word: one can construct cases in which the dropped terms happened to cancel other noise.

### Baselines

The baseline of the street example also works here, and it may even depend on the state. For any function $b(s_t)$ that does not look at the action,

```math
\mathbb{E}_{a_t\sim\pi_\theta}\big[\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace b(s_t)\big]=b(s_t)\sum_a\pi_\theta(a\mid s_t)\nabla_\theta\log\pi_\theta(a\mid s_t)=0,
```

because $b(s_t)$ can be pulled out of the sum and the mean score is zero. In the language of Chapter 3 this is a control variate: we subtract something whose mean we know. The natural choice is $b(s)=V^\pi(s)$, "what I usually get from here". Then $G_t-V^\pi(s_t)$ is a noisy value of the advantage, and

```math
\nabla_\theta J=\mathbb{E}\Big[\sum_t\gamma^t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\thinspace A^\pi(s_t,a_t)\Big].
```

Now the sign has a meaning. Actions that are better than average become more likely, the others less likely.

Two conditions are often violated in programs. The baseline must not depend on the action $a_t$. If it does, a correction is needed, which we discuss in the section on action-dependent baselines. And no gradient may flow through the baseline into the policy. If the value network shares layers with the policy, automatic differentiation would happily differentiate $V$ as well and produce terms that are in no theorem. In PyTorch one therefore calculates the advantages under `torch.no_grad()` or calls `.detach()`.

### A correct baseline can be a poor variance choice

Every baseline gives the right mean. Which one gives the smallest variance? Fix a state and write $g=\nabla\log\pi(a\mid s)$ for the score, a vector. The estimate is $g(G-b)$. As its variance we take the sum of the variances of all coordinates. This is the mean of the squared length minus the squared length of the mean. The mean does not depend on $b$, so we minimize $\mathbb E[\Vert g\Vert^2(G-b)^2\mid s]$. This is a parabola in $b$. Its derivative is $-2\mathbb E[\Vert g\Vert^2(G-b)\mid s]$, and setting it to zero gives

```math
b^\ast(s)=\frac{\mathbb{E}[\Vert g\Vert ^2G\mid s]}
{\mathbb{E}[\Vert g\Vert ^2\mid s]}.
```

So the best baseline is a *weighted* mean of the returns. Actions with a large score, and these are the rare ones, count more. For the streets, $\Vert g\Vert^2$ is 0.04 for left and 0.64 for right. The formula gives $(0.8\cdot0.04\cdot5+0.2\cdot0.64\cdot3)/(0.8\cdot0.04+0.2\cdot0.64)=0.544/0.16=3.4$, as we found before. (If each coordinate of the gradient may have its own baseline, use the square of this coordinate instead of $\Vert g\Vert^2$.)

The value $V(s)=\mathbb E[G\mid s]$ solves another problem. It is the best *prediction* of the return. In most programs it is used anyway, because it is easy to learn, serves all coordinates, and is good enough. Just do not call it optimal.

### Every estimate in numbers: the battery robot

Now we take the robot of Chapter 27. Its battery is full (F) or low (L). In both states it can deliver or charge. At full battery, delivering earns 7 euros, and in the evening the battery is full or low with probability $1/2$ each. At low battery, delivering earns 7 and the battery stays low, or, with probability $1/2$, the robot stops in the street, which costs 1, and everything is over. Charging earns nothing and leads to a full battery. The discount is $\gamma=0.8$. The best plan is to deliver when full and to charge when low, with the value 25 from a full battery.

Our policy has two logits. Let $p=\sigma(\theta_F)$ be the probability to deliver at full battery and $q=\sigma(\theta_L)$ the probability to charge at low battery. We start with $\theta=(0,0)$, a robot that throws a coin.

*Values by hand.* At full battery, delivering is worth $7+0.4V_F+0.4V_L$ and charging $0.8V_F$. With one half each, $V_F=3.5+0.6V_F+0.2V_L$. At low battery, charging is worth $0.8V_F$ and delivering $3+0.4V_L$, so $V_L=1.5+0.4V_F+0.2V_L$. The solution is $V_F=12.92$ and $V_L=8.33$. For the actions this gives $Q(F,\text{deliver})=15.5$, $Q(F,\text{charge})=10.33$, $Q(L,\text{charge})=10.33$ and $Q(L,\text{deliver})=6.33$.

*The gradient by hand.* We need one more ingredient, how often each state is visited. Let $n_F$ and $n_L$ be the expected numbers of visits, where a visit at time $t$ counts $\gamma^t$. From full, the robot returns to full with probability $\frac12\cdot\frac12+\frac12=0.75$ and goes to low with 0.25. From low, it goes to full with 0.5 and stays with 0.25. So $n_F=1+0.8(0.75n_F+0.5n_L)$ and $n_L=0.8(0.25n_F+0.25n_L)$. This gives $n_F=10/3$ and $n_L=5/6$.

At one visit of the full state, the mean of score times advantage is, as with the streets, $p(1-p)$ times the difference of the two action values. Together:

```math
\frac{\partial J}{\partial\theta_F}=\frac{10}3\cdot\frac14\cdot(15.5-10.33)=4.31,\qquad
\frac{\partial J}{\partial\theta_L}=\frac56\cdot\frac14\cdot(10.33-6.33)=0.83.
```

The difference in the low state is almost as important as in the full state, 4 against 5.17. Its gradient is five times smaller, only because the robot is rarely there.

```python
# The battery robot with a random policy: exact gradient and four ways to sample it.
import numpy as np
F, L, END = 0, 1, 2
GAMMA = 0.8
# P[state, action, next state]; action 0 is deliver, action 1 is charge.
P = np.zeros((3, 2, 3))
P[F, 0, [F, L]] = 0.5
P[L, 0, [L, END]] = 0.5
P[[F, L], 1, F] = 1.0
P[END, :, END] = 1.0
R = np.array([[7.0, 0.0], [3.0, 0.0], [0.0, 0.0]])

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def table(theta):
    """theta[0]: logit of delivering when full; theta[1]: logit of charging when low."""
    p, q = sigmoid(np.asarray(theta, float))
    return np.array([[p, 1 - p], [1 - q, q], [1.0, 0.0]])

def solve(pi, gamma=GAMMA):
    """Values, action values and discounted numbers of visits from a full battery."""
    move = np.einsum("sa,sat->st", pi, P)
    A = np.eye(3) - gamma * move
    V = np.linalg.solve(A[:2, :2], (pi * R).sum(1)[:2])
    V = np.append(V, 0.0)
    visits = np.linalg.solve(A[:2, :2].T, [1.0, 0.0])
    return V, R + gamma * P @ V, visits

def gradient(theta):
    """Policy-gradient theorem, one logit per state."""
    pi = table(theta)
    V, Q, visits = solve(pi)
    spread = pi[:2, 0] * pi[:2, 1]             # p (1 - p) in each state
    better = np.array([Q[F, 0] - Q[F, 1], Q[L, 1] - Q[L, 0]])
    return visits * spread * better

theta = np.zeros(2)
V, Q, visits = solve(table(theta))
print("V:", np.round(V[:2], 3), " Q(full):", np.round(Q[F], 3),
      " Q(low):", np.round(Q[L], 3), " visits:", np.round(visits, 3))
h = 1e-5
slope = [(solve(table(theta + h * e))[0][F] - solve(table(theta - h * e))[0][F])
         / (2 * h) for e in np.eye(2)]
print("gradient, theorem:", np.round(gradient(theta), 4), " differences:",
      np.round(slope, 4))

def episodes(theta, n, rng, horizon=60):
    """Arrays (time, episode): state, score vector, reward, next state, alive."""
    pi = table(theta)
    s, out = np.zeros(n, int), []
    for t in range(horizon):
        a = (rng.random(n) > pi[s, 0]).astype(int)
        luck = rng.random(n) < 0.5
        moved = np.where(luck, s, np.minimum(s + 1, END))
        s2 = np.where(a == 0, moved, F)
        s2 = np.where(s == END, END, s2)
        r = np.where((s == L) & ~luck, -1.0, 7.0) * (a == 0) * (s != END)
        score = np.zeros((n, 2))
        score[:, 0] = (s == F) * ((a == 0) - pi[F, 0])
        score[:, 1] = (s == L) * ((a == 1) - pi[L, 1])
        out.append((s, score, r, s2, s != END))
        s = s2
    return map(np.array, zip(*out))

rng = np.random.default_rng(0)
S, Z, Rw, S2, on = episodes(theta, 200_000, rng)
disc = GAMMA ** np.arange(len(S))[:, None]
G = np.zeros_like(Rw)                          # discounted return from step t on
for t in reversed(range(len(Rw))):
    G[t] = Rw[t] + (GAMMA * G[t + 1] if t + 1 < len(Rw) else 0)
delta = Rw + GAMMA * V[S2] - V[S]
gae = np.zeros_like(Rw)
for t in reversed(range(len(Rw))):
    gae[t] = delta[t] + (GAMMA * 0.95 * gae[t + 1] if t + 1 < len(Rw) else 0)
weights = {"whole return": np.broadcast_to(G[0], G.shape),
           "reward to go": disc * G,
           "minus V": disc * (G - V[S]),
           "GAE 0.95, exact V": disc * gae,
           "TD error, exact V": disc * delta,
           "no discount factor": G - V[S]}
print("exact:", np.round(gradient(theta), 3))
for name, w in weights.items():
    g = (w[..., None] * Z).sum(0)
    print("%-19s mean %s  variance %s" % (name, np.round(g.mean(0), 2),
                                          np.round(g.var(0), 1)))

# Exact gradient ascent, and a jump that is too large.
theta = np.zeros(2)
for k in range(201):
    if k in (0, 1, 5, 20, 50, 200):
        pi = table(theta)
        print("step %3d: deliver when full %.3f, charge when low %.3f, value %.2f"
              % (k, pi[F, 0], pi[L, 1], solve(pi)[0][F]))
    theta = theta + 0.1 * gradient(theta)
```

The program confirms the values and the gradient, also by finite differences: it changes each logit a little and solves the equations again. Then it plays 200,000 episodes and calculates one estimate from each.

| weight of the score at step $t$ | mean of the estimate | variance for $\theta_F$ | variance for $\theta_L$ |
|---|---:|---:|---:|
| exact gradient | (4.31, 0.83) | | |
| return of the whole episode | (4.23, 0.89) | 671 | 245 |
| $\gamma^tG_t$, reward-to-go | (4.30, 0.84) | 88 | 11 |
| $\gamma^t(G_t-V(s_t))$ | (4.30, 0.84) | 17.9 | 4.2 |
| $\gamma^t$ times GAE with $\lambda=0.95$ | (4.30, 0.84) | 15.3 | 3.9 |
| $\gamma^t$ times the TD error | (4.31, 0.83) | 4.7 | 2.0 |
| $G_t-V(s_t)$ without $\gamma^t$ | (15.32, 3.91) | 345 | 27 |

The first five rows have the same mean within the sampling error, and the variance falls by a factor of 140. The number of episodes that we need for a given accuracy falls by the same factor. This is the reason for all the machinery that follows. The rows with GAE and with the TD error use the *exact* values, which nobody has in practice. We come back to this under "The critic". The last row belongs to the next section.

Following the exact gradient with the step 0.1, the value rises from 12.92 to 18.89 after 5 steps, 23.53 after 20, 24.52 after 50 and 24.89 after 200. The best possible is 25. Progress becomes slower and slower, because the slope $p(1-p)$ disappears when the policy becomes certain.

### The discount factor that programs leave out

Compare our formula with a typical program. The formula has the factor $\gamma^t$ in front of the score. Almost no program has it. Is this a mistake?

By our derivation the factor belongs to the objective "discounted return from the start". Think of a state that is reached after 50 steps, with $\gamma=0.9$. Its rewards count $0.9^{50}\approx0.005$ in this objective. The correct gradient therefore hardly cares about what the agent does there. In practice we usually *do* care. We want a robot that still walks well after a minute. So programs give equal weight to all visited states, and use $\gamma$ only inside the advantage. The last row of the table shows the result for our robot. The mean is $(15.32,3.91)$ instead of $(4.31,0.83)$. It is not just longer. The ratio of the two components is 0.255 and not 0.194, because the low state comes later and was discounted more.

One could hope that the program follows the gradient of some *other* reasonable objective. In general it does not follow the gradient of any function. A small example proves it. A first action decides with probability $p$ whether a second decision is reached. The first step pays nothing. At the second decision, an action with probability $q$ earns 1. The policy has a separate logit for each decision, $u$ and $v$. The discounted objective is $J=\gamma pq$. Write $p'=p(1-p)$ and $q'=q(1-q)$ for the slopes. The gradient is $(\gamma p'q,\ \gamma pq')$. If we leave out the outer discount, the second component belongs to time 1 and loses its $\gamma$. We get the field $(\gamma p'q,\ pq')$.

If this were the gradient of a smooth function $H(u,v)$, the order of two derivatives would not matter: $\partial^2H/\partial v\partial u=\partial^2H/\partial u\partial v$. But differentiating the first component by $v$ gives $\gamma p'q'$, and differentiating the second by $u$ gives $p'q'$. They differ for every $\gamma\ne1$. So there is no such $H$. A different learning rate does not help either, because the two components are wrong by different factors.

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

Nota and Thomas (2020) prove in general that the update without the outer discount need not be the gradient of any function. They also construct a case in which it leads to the worst possible policy, for the discounted *and* for the undiscounted objective. Che, Vasan and Mahmood (2023) propose a correction of the weights that is less noisy than $\gamma^t$. What should you say in an interview? The usual update is a sensible heuristic that treats all visited states as equally important. For tasks without an end and $\gamma$ near 1 it is close to the gradient of the average reward. It is not the gradient of the discounted return, and one should not claim it is.

### Why policy gradients have high variance

Even with a baseline the noise remains the main problem. It has three sources.

The first is the *length*. With reward-to-go, a reward at the end of an episode of 1,000 steps appears in the weights of all 1,000 actions. One lucky event at the end praises them all. Only many episodes can tell which of them mattered. The second is the *score*. For a softmax with probabilities $\pi(a)$, the mean squared length of the score with respect to the logits is

```math
\mathbb E\Vert e_a-\pi\Vert_2^2=\mathbb E\big[1-2\pi(a)\big]+\sum_b\pi(b)^2=1-\sum_a\pi(a)^2,
```

where $e_a$ is the vector with a 1 at the chosen action. This number is moderate and even goes to zero when the policy becomes certain. But for a Gaussian policy with a small spread $\sigma$ the score grows like $1/\sigma$, as we will see. The third is the *scale of the rewards*. If all rewards are multiplied by 100, the gradient estimate is multiplied by 100, and its variance by 10,000. So a learning rate has no meaning without the scale of the rewards. If you compare two runs, say how rewards and advantages were scaled.

## Policies: from network outputs to probabilities

The theorem needs only two things from a policy. We must be able to draw an action, and we must be able to calculate $\log\pi_\theta(a\mid s)$ and its derivative. This section shows how both are done for the usual kinds of actions, and which mistakes are typical.

### Policy parameterizations: discrete actions

For a finite list of actions, the network outputs one number $z_a$ per action, the logits. The softmax turns them into probabilities, $\pi(a)=e^{z_a}/\sum_be^{z_b}$. So $\log\pi(a)=z_a-\log\sum_be^{z_b}$. Differentiate by $z_c$. The first term gives 1 if $c=a$ and 0 otherwise. The second gives $e^{z_c}/\sum_be^{z_b}=\pi(c)$. As a vector, the score with respect to the logits is

```math
\nabla_z\log\pi(a)=e_a-\pi .
```

*By hand.* Let $\pi=(0.5,0.3,0.2)$, and the second action had the advantage 2. The update direction is $2\cdot\big((0,1,0)-(0.5,0.3,0.2)\big)=(-1,1.4,-0.4)$. The chosen action goes up, the others go down in proportion to their probabilities, and the components sum to zero.

The **entropy** $\mathcal H(\pi)=-\sum_a\pi(a)\log\pi(a)$ measures how random the policy is. It is 0 for a certain choice and at most $\log n$ for $n$ actions. Here it is $0.5\cdot0.693+0.3\cdot1.204+0.2\cdot1.609=1.03$, compared with $\log3=1.10$.

**Forbidden actions.** Often some actions are not possible: a chess piece cannot leave the board. One sets their logits to $-\infty$ before the softmax. They get the probability zero, and the others share the rest. This is again a proper softmax policy, whose choice of actions depends on the state, so the theorem holds for it. The mask belongs to the state. It must be stored, and exactly the same mask must be used when the probabilities are calculated again during training. The alternative, a penalty for impossible actions, teaches the same thing slowly. Huang and Ontañón (2020) justify the masking and report that it becomes more important as the number of invalid actions grows.

### Gaussian actions

For a continuous action, such as a torque, the network outputs a mean $\mu_\theta(s)$, and the action is drawn from a normal distribution around it. The spread $\sigma$ is either a learned number that is the same in all states, or a second output of the network. Since $\sigma$ must be positive, one learns $\log\sigma$. If the action has several coordinates, the simplest choice is to draw them independently of each other. The densities are multiplied, so the logarithms are added:

```math
\log\pi(a\mid s)=-\sum_j\Big[\frac{(a_j-\mu_j)^2}{2\sigma_j^2}+\log\sigma_j+\frac12\log2\pi\Big].
```

Differentiating gives the scores for one coordinate:

```math
\frac{\partial\log\pi}{\partial\mu}=\frac{a-\mu}{\sigma^2},\qquad
\frac{\partial\log\pi}{\partial\sigma}=\frac{(a-\mu)^2-\sigma^2}{\sigma^3},\qquad
\frac{\partial\log\pi}{\partial\log\sigma}=\frac{(a-\mu)^2}{\sigma^2}-1 .
```

Read them with a positive advantage. The mean moves towards the action that worked. The spread grows if this action was more than one $\sigma$ away from the mean, and shrinks if it was closer. This is quite sensible: if surprising actions pay off, look further away.

*By hand.* Let $\mu=0$, $\sigma=0.5$ and $a=1$, with the advantage 1. The score for the mean is $1/0.25=4$, and for $\log\sigma$ it is $4-1=3$. With $\sigma=0.1$ and an action that is just as unusual, $a=0.2$, the score for the mean is $0.2/0.01=20$. So the smaller the spread, the larger the score. Its typical size is $1/\sigma$. This is the noise problem of nearly deterministic policies.

The entropy of a Gaussian is $\log\sigma+\frac12\log(2\pi e)$, which is $\log\sigma+1.419$. It depends only on the spread. And it is an entropy of a *density*, so it can be negative. For $\sigma=0.2$ it is −0.19. A negative entropy on the dashboard is no error for continuous actions.

There are two dangers. If $\sigma$ shrinks too fast, the agent stops trying things, and the probabilities of slightly different actions become extreme. If $\sigma$ is kept too large, the actions remain noisy, and the result of training looks worse than it is. For the final use one often takes the mean $\mu$ instead of a random draw. This is a different policy, so it must be tested separately.

### Bounded actions

A motor has a limit. Suppose only actions between −1 and 1 are possible, but a Gaussian can produce any number. There are three common solutions, and each has its own trap.

**Solution 1: cut.** Draw $u$ from the Gaussian and send $a=\mathrm{clip}(u,-1,1)$ to the motor. Which probability do we use in the gradient? There are two correct answers. We may regard the cutting as a part of the *world*. Then our action is $u$, we store $u$, and we use the ordinary Gaussian density of $u$. The theorem holds without any change. Or we regard $a$ as our action. Then the policy is not a Gaussian any more. All draws above 1 become exactly 1, so the number 1 has a positive probability, the whole mass $\Phi((\mu-1)/\sigma)$ of the upper tail, where $\Phi$ is the distribution function of the standard normal. At the bounds one uses the logarithm of this mass. Both ways are unbiased, and Fujita and Maeda (2018) prove that the second has the smaller variance.

The wrong answer is a mixture: to store the cut action $a$ and to put it into the Gaussian density. The density at 1 is not the probability of "1 or more". The program below calculates how wrong this is. (You will read that a cut Gaussian gives a "biased" gradient. Our calculation shows when: with the stored $u$ it does not.)

**Solution 2: squash.** Send $a=\tanh(u)$. This function maps all numbers into the open interval $(-1,1)$, and it can be inverted. So $a$ has a density. How large is it? A short interval of width $du$ around $u$ is mapped to an interval of width $da=(1-\tanh^2u)\thinspace du$. Both contain the same probability. The density is probability per width, so it is divided by the factor $1-\tanh^2u$:

```math
\log\pi(a\mid s)=\log\mathcal{N}(u;\mu,\sigma^2)-\sum_j\log\big(1-\tanh^2(u_j)\big).
```

The sum goes over the coordinates of the action. If the range is not $(-1,1)$ but is stretched by a factor $c_j$, subtract $\log c_j$ for each coordinate too. In a program, do not calculate $\log(1-\tanh^2u)$ directly. For $u=10$ the tanh is rounded to 1 in single precision and the logarithm is $-\infty$. The equal expression $2(\log2-u-\log(1+e^{-2u}))$ has no such problem.

When does the correction matter? In a *ratio* of two policies at the same $u$ it is the same number in both densities and cancels. In the *entropy* it does not cancel, as the next table shows.

**Solution 3: a distribution that is bounded by nature.** The Beta distribution lives on $(0,1)$, with the density proportional to $x^{\alpha-1}(1-x)^{\beta-1}$, and can be stretched to any interval. The network outputs $\alpha$ and $\beta$. If both are kept above 1, the density has a single peak inside. Chou, Maturana and Scherer (2017) proposed it for policy gradients and report faster learning than with a Gaussian on several control tasks.

```python
# Bounded actions: which log-probability gives the right gradient?
import math
import torch
from torch.distributions import Beta, Normal
torch.manual_seed(0)
D = torch.float64
mu, sigma, n = 0.5, 1.0, 2_000_000

def reward(a):
    return -(a - 2.0) ** 2                     # the best allowed action is the bound 1

def value(m):                                  # exact value by a fine sum over u
    u = torch.linspace(m - 9, m + 9, 400_001, dtype=D)
    density = Normal(torch.tensor(m, dtype=D), sigma).log_prob(u).exp()
    return (density * reward(u.clamp(-1, 1))).sum() * (u[1] - u[0])

true = (value(mu + 1e-4) - value(mu - 1e-4)) / 2e-4
u = mu + sigma * torch.randn(n, dtype=D)
a = u.clamp(-1, 1)
b = reward(a).mean()                           # a baseline
m = torch.full((n,), mu, dtype=D, requires_grad=True)
gauss = Normal(m, sigma)
upper, lower = Normal(0, 1).cdf(m - 1), Normal(0, 1).cdf(-1 - m)
mass = torch.where(a >= 1, upper.log(), torch.where(a <= -1, lower.log(),
                                                   gauss.log_prob(a)))
print("true slope %.4f" % true)
for name, lp in (("Gaussian, stored u", gauss.log_prob(u)),
                 ("Gaussian, clipped a", gauss.log_prob(a)),
                 ("tail masses at the bounds", mass)):
    score, = torch.autograd.grad(lp.sum(), m)
    g = score * (reward(a) - b)
    print("%-26s mean %7.4f  variance %.2f" % (name, g.mean(), g.var()))

# Entropies: of the Gaussian, of the squashed action, of a Beta policy on (-1, 1).
for s in (0.2, 0.5, 1.0, 2.0, 4.0):
    z = s * torch.randn(n, dtype=D)
    log_jac = 2 * (math.log(2) - z - torch.nn.functional.softplus(-2 * z))
    print("sigma %.1f: entropy before tanh %.3f, after tanh %.3f, |a| > 0.95: %.0f%%"
          % (s, Normal(0, s).entropy(), Normal(0, s).entropy() + log_jac.mean(),
             100 * (z.tanh().abs() > 0.95).double().mean()))
print("uniform on (-1, 1): %.3f" % math.log(2))
for alpha, beta in ((1.0, 1.0), (2.0, 2.0), (8.0, 2.0)):
    d = Beta(torch.tensor(alpha), torch.tensor(beta))
    print("Beta(%.0f, %.0f) stretched to (-1, 1): mean %.2f, entropy %.3f"
          % (alpha, beta, 2 * d.mean - 1, d.entropy() + math.log(2)))
```

The reward in the first part is $-(a-2)^2$, so the best allowed action is the upper bound. The policy has $\mu=0.5$ and $\sigma=1$. The program compares the mean estimate of $dJ/d\mu$ with the true slope.

| log-probability used | mean | variance |
|---|---:|---:|
| true slope | 2.319 | |
| Gaussian density of the stored $u$ | 2.318 | 8.92 |
| tail mass at the bounds | 2.319 | 8.18 |
| Gaussian density of the cut action | 1.707 | 5.67 |

The mixture is wrong by a quarter, and more data do not help. Notice that it has the *smallest* variance. A calm curve is no proof of a correct program.

| spread $\sigma$ of $u$ | entropy of $u$ | entropy of $\tanh u$ | actions beyond ±0.95 |
|---:|---:|---:|---:|
| 0.2 | −0.19 | −0.23 | 0% |
| 0.5 | 0.73 | 0.50 | 0% |
| 1 | 1.42 | 0.67 | 7% |
| 2 | 2.11 | 0.00 | 36% |
| 4 | 2.81 | −2.35 | 65% |

This second table explains a strange behaviour of many robot policies. The entropy of the latent Gaussian grows with $\sigma$ forever. But a wide Gaussian behind a tanh gives almost only the two extreme actions, which is not very random at all. The largest possible entropy on $(-1,1)$ is $\log2=0.69$, for the uniform distribution. So an entropy bonus on $u$ pushes the policy towards full throttle in both directions, a bonus on $a$ pushes it towards the uniform distribution. He et al. (2026) report exactly this for PPO on a simulated leg with 80 muscles: with a bonus on the latent entropy, 71 percent of the actions were near a bound, with a bonus on the entropy of the executed action 19 percent.

**Practice.** In PPO, the old and the new Gaussian policy both execute $a=1+2\tanh u$. The old latent policy has mean 0, the new one has mean 0.5, and both have variance one. The rollout stored $u=0.5$. What is the probability ratio for this action?

**Solution.** Both policies use the same map. At the same stored $u$, both subtract the same $\log[2(1-\tanh^2u)]$, so this term cancels in the difference of the log-densities. The constants of the Gaussians cancel too. The log ratio is $-\frac12(0.5-0.5)^2+\frac12(0.5-0)^2=0.125$, and the ratio is $e^{0.125}\approx1.133$. If the action were cut instead of squashed and we worked with the executed action, this calculation would not apply, because cutting has no inverse.

### An action with several parts

Many actions consist of parts: seven torques, or a unit, a command and a target in a game. If the parts are drawn independently given the state, $\log\pi(a\mid s)=\sum_j\log\pi_j(a_j\mid s)$. If later parts depend on earlier ones, as the words of a sentence do, each term is conditional on the parts before it, and the sum remains.

There is only *one* advantage for the whole action, and only one probability ratio, the product of the ratios of the parts. A program that clips the ratio of every coordinate separately optimizes something else. This is not always worse, but one should know it. Le Bail et al. (2026) study the choice for actions with up to 50 parts. In their path-finding tasks the common ratio was best with few parts, and separate ratios were best in the larger problems, where the product of many ratios becomes very noisy.

**Why stochastic policies?** If the state is fully known, there is always an optimal policy without randomness (Chapter 27). We use random ones for three reasons. The agent has to try actions to compare them. The mean over random actions makes $J$ a smooth function of $\theta$, even if the reward jumps. And if different situations look alike, or in games against an opponent, randomness can be optimal. For continuous actions there is also a gradient formula for policies without randomness. It needs the slope of a critic with respect to the action (Chapter 30).

### Behavioural cloning as a special case

Suppose an expert has shown us actions $a_t^{\mathrm{exp}}$, and we train the policy to give them a high probability. The gradient of this supervised learning is $\sum_t\nabla\log\pi(a_t^{\mathrm{exp}}\mid s_t)$. It is the policy gradient with all weights equal to 1. So a policy gradient is supervised learning on one's *own* actions, where each example has a weight, and the weight may be negative.

The comparison shows what each method can do. Cloning learns only from actions that somebody showed. It cannot tell good ones from bad ones and never becomes better than its teacher, apart from averaging away the teacher's noise. The policy gradient can surpass the teacher, but it must find good actions by itself. In between lies cloning with weights, for example $e^{A/\beta}$, on recorded data. Then bad actions are ignored instead of pushed away (advantage-weighted regression, Chapter 30). The difference matters. A *negative* weight on a stored action pushes its log-probability towards $-\infty$ without end if the data are never refreshed. With fresh data this stops by itself, because an action that has become rare no longer appears.

## Actor-critic methods

### The critic

An **actor-critic** method learns two things at the same time. The **actor** is the policy. The **critic** is an estimate $V_\phi(s)$ of its value function, usually a second network with its own parameters $\phi$. The critic never acts. It only judges, and its judgement replaces the noisy return in the gradient of the actor.

How does the critic judge? After one step it compares what happened with what it expected. It had expected $V(s_t)$. It got $r_{t+1}$ and is now in a state worth $V(s_{t+1})$. The difference is the **TD error**

```math
\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t).
```

If $V$ is the true value function, the mean of $\delta_t$ for a given state and action is $Q^\pi(s_t,a_t)-V^\pi(s_t)=A^\pi(s_t,a_t)$. So the TD error is a one-sample estimate of the advantage. Compare it with the other estimate, $G_t-V(s_t)$. The TD error contains the randomness of one step, the return the randomness of the whole future. In the table for the robot the variances were 4.7 and 17.9.

But $V$ is never exact. What does its error do? For the full return, nothing bad: there $V$ is only a baseline, and any baseline keeps the mean right. For the TD error the story is different. The error of $V(s_t)$ is still harmless, for the same reason, because it does not depend on the action. The error of $V(s_{t+1})$ *does* depend on the action, since the action influences where we land. It enters the gradient as a bias. The critic need not be right in absolute terms, but it must rate the possible *next* states correctly relative to each other.

*By hand.* At low battery, let the critic say $V_F=V_L=10$, although the truth is 12.92 and 8.33. For charging, the mean TD error is $0.8\cdot10-10=-2$. For delivering it is $3+0.4\cdot10-10=-3$. The difference is 1, the true one is 4. The direction is right, but too weak. If the critic said $V_F=8$, $V_L=10$, charging would get $6.4-10=-3.6$, delivering still −3, and the robot would learn to do the wrong thing, no matter how many data it sees.

Between the two lies the estimate that uses $n$ real rewards and then the critic. Written as a sum it is $\delta_t+\gamma\delta_{t+1}+\cdots+\gamma^{n-1}\delta_{t+n-1}$, because the values in between cancel. **Generalized advantage estimation** (GAE; Schulman et al., 2016) averages all of them with the weights $(1-\lambda)\lambda^{n-1}$, where $\lambda$ is between 0 and 1. How often does $\delta_{t+l}$ appear? In every estimate with $n>l$. Their weights add up to $(1-\lambda)(\lambda^l+\lambda^{l+1}+\cdots)=\lambda^l$. So

```math
\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}=\delta_t+\gamma\lambda\hat A_{t+1}.
```

The second form is a rule for a program: walk backwards through the recording. The critic learns by regression. Its target is $\hat G_t=\hat A_t+V(s_t)$, the $\lambda$-return, held fixed as a number, and its loss is the squared error. No gradient goes through the target.

### GAE, bootstrapping, and the end of an episode

The two ends of the scale are the best test of a program. At $\lambda=0$ the advantage is $\delta_t$. At $\lambda=1$ the values in between cancel. With three steps,

```math
\delta_0+\gamma\delta_1+\gamma^2\delta_2=r_1+\gamma r_2+\gamma^2r_3+\gamma^3V(s_3)-V(s_0),
```

because $+\gamma V(s_1)$ in the first error meets $-\gamma V(s_1)$ in the second, and so on. What remains is the observed return, plus the critic's opinion of the last state, minus the baseline. So even at $\lambda=1$ the critic has some influence, at the place where the recording stops.

*By hand.* Rewards $(1,2,3)$, values $(0.4,0.5,0.6)$, last value 0.7, $\gamma=0.9$. The TD errors are $1+0.45-0.4=1.05$, $2+0.54-0.5=2.04$ and $3+0.63-0.6=3.03$. With $\lambda=1$, going backwards, the advantages are 3.03, then $2.04+0.9\cdot3.03=4.767$, then $1.05+0.9\cdot4.767=5.340$. Directly: $1+1.8+2.43+0.5103-0.4=5.340$. With $\lambda=0.5$ the first one is $1.05+0.45\cdot(2.04+0.45\cdot3.03)=2.582$.

The *end* of the recording needs care. There are two different questions, and a program needs a flag for each.

*Is there a future?* If the robot has stopped in the street, the task is over and the value after the last step is 0. This is a true **termination**. If the simulation was only stopped after 200 steps, the future exists, we just do not see it. This is a **truncation**, and the critic's value of the last state must be used.

*Does the next entry of the array belong to the same episode?* After a termination *and* after a truncation the answer is no, and the sum of TD errors must stop. Also the value has to be that of the last state *before* the reset. Many environments reset themselves at once, and the observation they return already belongs to the next episode.

A third case is **padding**. When sequences of different lengths are stored in one table, for example answers of a language model, the empty places are neither states nor actions. They must be left out of the loss, of the averages, and of the normalization.

These mistakes do not crash. They change the advantages near every boundary, and through the recursion also those of the steps before. In our experiment below, a single wrong flag turns a solved task into a failure.

### Actor and critic learn at the same time

The critic describes the present policy. The actor changes this policy after every step. So the critic is always a little behind. How much does it matter? We test it on the robot. Eight robots work side by side, actor and critic are updated after every step with the one-step TD error, and we vary the two step sizes.

```python
# Actor and critic learn at the same time on the battery robot.
import numpy as np

def actor_critic(actor_step, critic_step, updates=2000, robots=8, seed=0, runs=200):
    """One-step actor-critic; returns the exact value of each run's final policy."""
    rng = np.random.default_rng(seed)
    theta, V = np.zeros((runs, 2)), np.zeros((runs, 3))
    s, age = np.zeros((runs, robots), int), np.zeros((runs, robots))
    row = np.arange(runs)[:, None]
    gap = []
    for k in range(updates):
        prob = sigmoid(theta)                  # deliver when full, charge when low
        wished = rng.random((runs, robots)) < prob[row, s]
        deliver = np.where(s == F, wished, ~wished)
        luck = rng.random((runs, robots)) < 0.5
        s2 = np.where(deliver, np.where(luck, s, s + 1), F)
        r = np.where((s == L) & ~luck, -1.0, 7.0) * deliver
        delta = r + GAMMA * V[row, s2] - V[row, s]
        score = wished - prob[row, s]
        weight = GAMMA ** age                  # the factor from the theorem
        for state in (F, L):
            here = s == state
            theta[:, state] += actor_step * (weight * delta * score * here).mean(1)
            V[:, state] += critic_step * (delta * here).mean(1)
        age = np.where(s2 == END, 0, age + 1)
        again = rng.random((runs, robots)) < 0.05      # begin a new episode at times
        s, age = np.where((s2 == END) | again, F, s2), np.where(again, 0, age)
        if k in (100, 500):
            exact = np.array([solve(table(th))[0][:2] for th in theta[:50]])
            gap.append(np.abs(exact - V[:50, :2]).mean())
    value = np.array([solve(table(th))[0][F] for th in theta])
    return value, gap

PAIRS = ((0.2, 0.2), (0.2, 0.002), (2.0, 0.2), (2.0, 0.02), (2.0, 0.002))
for actor, critic in PAIRS:
    v, gap = actor_critic(actor, critic)
    print("actor %.2f, critic %.3f: value %.1f +- %.1f, worst run %.1f, "
          "critic error after 100 and 500 updates %.1f, %.1f"
          % (actor, critic, v.mean(), v.std(), v.min(), *gap))
```

| step of the actor | step of the critic | final value (200 runs) | worst run | critic error after 100 updates |
|---:|---:|---:|---:|---:|
| 0.2 | 0.2 | 24.9 ± 0.0 | 24.8 | 3.6 |
| 0.2 | 0.002 | 24.2 ± 0.3 | 22.4 | 10.8 |
| 2 | 0.2 | 25.0 ± 0.0 | 24.9 | 3.4 |
| 2 | 0.02 | 25.0 ± 0.0 | 24.9 | 6.4 |
| 2 | 0.002 | 21.9 ± 4.5 | 15.0 | 9.6 |

The plus-minus is the spread between runs. Two lessons, and the first is a warning against too simple rules. A critic whose values are wrong by 8 or 10 did not prevent learning in most rows. Its error is large but similar in both states, so it acts like a poor baseline. The second lesson is the last row. A fast actor with a very slow critic fails in part of the runs, and the worst value, 15, is the value of the bold robot of Chapter 27, which never charges. In these runs the actor became certain before the critic knew that a full battery is worth more than an empty one. After that, the robot does not charge any more, so the actor has almost no gradient there.

The usual rule follows: *let the critic learn faster than the actor*, by a larger step size or by more updates. The theory makes the same demand in a stronger form, see "Two-timescale actor-critic" below.

**One network or two?** Actor and critic can share their first layers. This saves computing time and can help if the input is an image, because both need to recognize the same objects. But then both losses pull at the same weights, and a large value loss disturbs the policy. The weight $c_v$ of the value loss becomes important. With separate networks it hardly matters. For small inputs, separate networks are the safer choice. *Phasic policy gradient* (Cobbe et al., 2020) is a compromise. It trains the two networks separately and copies useful features from the critic to the actor in a separate phase.

### A2C and A3C

Successive steps of one episode resemble each other. A batch from a single robot would show, say, only the kitchen, and the network would forget the hall. DQN solves this with a memory of old experience. A policy gradient cannot simply do this, because it needs actions of the present policy. The other solution is to run many environments at the same time. At any moment they are in different situations.

**A3C** (Mnih et al., 2016) used many processes. Each had its own copy of the environment, calculated gradients from a few steps, and applied them to shared parameters without waiting for the others. The three letters A stand for *asynchronous advantage actor-critic*. **A2C** drops the first A. All environments make a step together, then one gradient is calculated from the common batch. This is easier to understand and to repeat, and it uses a GPU better, because one large batch goes through the network instead of many small ones.

A2C takes *one* gradient step per batch and throws the batch away. PPO, below, takes many. In fact, PPO with one epoch and one minibatch has the ratio 1 at its only step, so its clip does nothing, and what remains is A2C. Huang et al. (2022) showed that the two programs then produce exactly the same models if all other settings are equal.

A remark on words. The methods of this chapter are **on-policy**: they use data of the present or a very recent policy. "Actor-critic" does not mean on-policy. SAC and DDPG (Chapter 30) also have an actor and a critic, but their critic learns $Q$, which can be learned from old data, and the actor follows the critic instead of the recorded returns.

### The entropy bonus

A policy that has become certain sees nothing new. The street robots showed it. The usual medicine is a small reward for randomness. One adds $c_e$ times the entropy of the policy to the objective, with $c_e$ about 0.01 for discrete actions and often 0 for continuous ones.

What does it do exactly? Take one state with a softmax policy and the logits $z$. The bonus pushes the logit $z_b$ by $c_e\thinspace \partial\mathcal H/\partial z_b=-c_e\pi(b)\big(\log\pi(b)+\mathcal H\big)$. (Chapter 152 derives this in three lines.) The bracket is positive for actions that are more likely than $e^{-\mathcal H}$, so likely actions go down and unlikely ones go up. *By hand*, for $\pi=(0.9,0.1)$ the entropy is 0.325. The push on the first logit is $-0.9\cdot(-0.105+0.325)c_e=-0.198c_e$, on the second $+0.198c_e$. When is there a balance? The advantage pushes the first logit by $\pi_1\pi_2\Delta$, where $\Delta$ is the difference of the two action values, here $0.09\Delta$. Both are equal for $\Delta=2.2c_e$. In general, the policy stops at $\pi\propto e^{Q/c_e}$, and $2.2=\log(0.9/0.1)$ fits. So with $c_e=0.01$, action values that differ by more than a few hundredths still lead to a nearly certain choice. If the rewards are scaled by 100, the same bonus is 100 times weaker.

Two different things carry the name. The *entropy bonus* of PPO adds the entropy of the visited states to the loss. *Entropy regularization* (maximum-entropy learning) adds $-\tau\log\pi$ to every *reward*, so that the critic also contains the future entropy, and the agent looks for situations in which it can remain random. SAC does the second. Ahmed et al. (2019) examined why randomness helps. They conclude that it is not only the trying of new actions: in some environments a more random policy makes the landscape of the objective smoother, so that larger learning rates can be used.

An entropy bonus cannot replace real exploration. Independent random actions will not find a door that opens after 50 right moves (Chapter 31).

## Trust regions

### Why step size is hard for policies

In supervised learning a step that is too large is a nuisance. The next batch comes from the same data set and shows the error. In reinforcement learning the policy produces its own data. A step that is too large may produce a policy that sees only useless situations, and from these it cannot learn how to get back. So we need steps that are large enough to make progress and small enough to be safe.

But what does "small" mean? We could limit the change of the parameters. The next example shows why this is not good enough. Take one logit and reduce it by 3.

| old probability | new probability | KL divergence |
|---:|---:|---:|
| 0.5 | 0.047 | 0.855 |
| 0.9 | 0.309 | 0.768 |
| 0.99 | 0.831 | 0.145 |
| 0.999 | 0.980 | 0.016 |

The step in the parameter is always the same. In the first row it turns a coin toss into a near refusal. In the last row nothing important happens. What counts is the change of the *behaviour*, not of the numbers in the network. So we should measure distances between policies.

### Measuring the change of a policy

The **Kullback-Leibler divergence** (Chapter 3) of an old policy $\pi$ and a new policy $\pi'$ in one state is $D_{\mathrm{KL}}(\pi\Vert\pi')=\sum_a\pi(a)\log\frac{\pi(a)}{\pi'(a)}$. It is zero if both are equal and positive otherwise. The numbers in the last column are of this kind. For the first row: $0.5\log\frac{0.5}{0.047}+0.5\log\frac{0.5}{0.953}=1.18-0.32=0.86$. We average it over the states that the old policy visits.

For small steps the KL divergence has a simple shape. Let the parameters change by $\delta$, and write $\ell_a(\delta)=\log\pi_{\theta+\delta}(a)$. The divergence is $\sum_a\pi(a)\big(\ell_a(0)-\ell_a(\delta)\big)$. Expand to second order:

```math
D_{\mathrm{KL}}\approx-\sum_a\pi(a)\Big[\nabla\ell_a^\top\delta+\tfrac12\delta^\top\nabla^2\ell_a\delta\Big].
```

The first term is zero, because the mean score is zero. For the second we need the mean of the matrix $\nabla^2\log\pi$. Differentiate $\nabla\log\pi=\nabla\pi/\pi$ once more: $\nabla^2\log\pi=\nabla^2\pi/\pi-\nabla\log\pi\nabla\log\pi^\top$. The mean of the first part is $\sum_a\nabla^2\pi(a)=\nabla^21=0$. So only the second part remains, and

```math
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\theta+\delta})\approx\tfrac12\delta^\top F\delta,\qquad F=\mathbb{E}\big[\nabla\log\pi\nabla\log\pi^\top\big].
```

The matrix $F$ is the **Fisher information**. It is the mean of score times score. So the KL divergence behaves like half a squared distance, and $F$ says how strongly each direction of the parameters changes the behaviour. For one logit, the score is $1-p$ with probability $p$ and $-p$ with probability $1-p$, so $F=p(1-p)^2+(1-p)p^2=p(1-p)$. A step of 3 has the approximate divergence $\frac12\cdot9\thinspace p(1-p)$. For the four rows of the table this gives 1.125, 0.405, 0.045 and 0.004. The order is right, the numbers are not: a step of 3 is not small.

### Natural policy gradient

Now we can ask the right question. Among all steps that change the behaviour by at most $\epsilon$, which one increases the objective most? For small steps the increase is $g^\top\delta$, where $g=\nabla J$. So

```math
\max_\delta\ g^\top\delta\qquad\text{such that}\qquad\tfrac12\delta^\top F\delta\le\epsilon.
```

At the best point the gradient of the objective must be a multiple of the gradient of the constraint (Lagrange, Chapter 5), $g=\nu F\delta$ with a number $\nu>0$. So $\delta=\frac1\nu F^{-1}g$: the direction is $F^{-1}g$. Its length follows from the constraint. Insert it: $\frac12\frac1{\nu^2}g^\top F^{-1}g=\epsilon$, so $\frac1\nu=\sqrt{2\epsilon/(g^\top F^{-1}g)}$. Together,

```math
\delta=\sqrt{\frac{2\epsilon}{g^\top F^{-1}g}}\thinspace F^{-1}g .
```

The direction $F^{-1}g$ is the **natural gradient** (Kakade, 2002).

*By hand, one logit.* At the streets, $g=2p(1-p)$ and $F=p(1-p)$. The natural gradient is 2, the difference of the two rewards, whatever $p$ is. The factor $p(1-p)$ that made learning slow has disappeared.

*By hand, the robot.* Each logit concerns its own state, so $F$ is diagonal, with the entries $d(s)\thinspace p(1-p)$, where $d(s)=(1-\gamma)n_s$ is the share of discounted time in $s$. The gradient was $n_s\thinspace p(1-p)$ times the difference of the action values. Dividing, everything cancels but the difference and a common factor $1/(1-\gamma)$. The ordinary gradient was $(4.31,0.83)$. The natural one is proportional to $(5.17,4)$. It does not neglect the low state because it is visited rarely.

There is a second way to see the advantage. Suppose somebody describes the same policies with other parameters, for example $\theta=\phi^3$. The ordinary gradient step then leads to a different policy. The natural step, for small steps, leads to the same one. To see why, let $\delta_\theta=B\delta_\phi$ be the change of coordinates. The chain rule gives $g_\phi=B^\top g_\theta$ and $F_\phi=B^\top F_\theta B$. So $\delta_\phi=F_\phi^{-1}g_\phi=B^{-1}F_\theta^{-1}g_\theta$, and $B\delta_\phi=F_\theta^{-1}g_\theta$, the old step.

```python
# The same size of step in the parameters and in the policy, on the battery robot.
import numpy as np

def kl(old, new):
    """KL(old || new) of the action choice in the states full and low."""
    o, n = old[:2], np.maximum(new[:2], 1e-300)
    return (o * np.log(o / n)).sum(1)

def step_with_budget(theta, direction, budget):
    """Longest step whose mean KL, weighted by the old visits, is the budget."""
    old = table(theta)
    visits = solve(old)[2]
    w = visits / visits.sum()
    lo, hi = 0.0, 1.0
    cost = lambda t: w @ kl(old, table(theta + t * direction))
    while cost(hi) < budget and hi < 1e6:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cost(mid) < budget else (lo, mid)
    return theta + lo * direction

def natural(theta):
    pi = table(theta)
    visits = solve(pi)[2]
    fisher = visits * pi[:2, 0] * pi[:2, 1]    # diagonal; common factor left out
    return gradient(theta) / fisher

print("gradient", np.round(gradient(np.zeros(2)), 2),
      " natural gradient", np.round(natural(np.zeros(2)), 2))
for start in ((0.0, 0.0), (0.0, -6.0)):
    for name, rule in (("ordinary", gradient), ("natural", natural)):
        theta, path = np.array(start), []
        for k in range(31):
            path.append(solve(table(theta))[0][F])
            theta = theta + 0.1 * rule(theta)
        print("start %s, %-8s, fixed step: value after 0, 3, 10, 30 steps:"
              % (start, name), np.round([path[i] for i in (0, 3, 10, 30)], 2))
        theta, path = np.array(start), []
        for k in range(10):
            path.append(solve(table(theta))[0][F])
            theta = step_with_budget(theta, rule(theta), 0.02)
        print("start %s, %-8s, KL 0.02:    value after 0, 3, 6, 9 steps:   "
              % (start, name), np.round([path[i] for i in (0, 3, 6, 9)], 2))

# One step of equal length in the logit, for four present policies.
for p in (0.5, 0.9, 0.99, 0.999):
    t = np.log(p / (1 - p))
    q = sigmoid(t - 3.0)
    d = p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    print("p = %.3f, logit - 3: new p = %.3f, KL %.3f, p(1-p)/2 * 9 = %.3f"
          % (p, q, d, 4.5 * p * (1 - p)))
```

We start once from the coin-tossing robot and once from a robot that almost never charges at low battery, with $q=0.0025$. "Fixed step" adds 0.1 times the direction. "KL 0.02" makes the step exactly so long that the behaviour changes by 0.02.

| start | direction | fixed step: value after 3, 10, 30 steps | KL 0.02: value after 3, 6, 9 steps |
|---|---|---|---|
| (0, 0) | ordinary | 17.2, 21.6, 24.1 | 18.2, 23.3, 25.0 |
| (0, 0) | natural | 20.0, 24.9, 25.0 | 19.0, 23.8, 25.0 |
| (0, −6) | ordinary | 12.9, 14.1, 14.7 | 14.0, 15.0, 17.0 |
| (0, −6) | natural | 13.7, 19.4, 25.0 | 14.1, 16.7, 21.5 |

From the easy start, both directions work, and measuring the step by the KL divergence already gives most of the gain. From the bad start, the ordinary gradient with a fixed step gets stuck below 15, the value of the bold robot. It hardly notices that charging would be better, because the action that shows it is so rare. The natural gradient is not confused by this. The exact values were used here. With samples, one would also have to *see* a charging robot often enough to know the advantage, and no geometry can replace this.

### TRPO

**Trust region policy optimization** (Schulman et al., 2015) turns the natural gradient into a method for neural networks. It adds two things: a better objective for the step, and a check.

*The objective.* We have data from the old policy and want to judge a new one that is close to it. The data contain the old actions. If the new policy takes an action $r$ times as often as the old one, we count this action $r$ times. This is importance sampling:

```math
L_{\text{old}}(\theta)=\mathbb{E}_{s,a\sim\pi_{\text{old}}}\Big[\frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)}\hat A(s,a)\Big],\qquad\text{such that}\quad \mathbb{E}_s\big[D_{\mathrm{KL}}(\pi_{\text{old}}(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))\big]\le\epsilon.
```

This $L$ is called the **surrogate** objective, which means "substitute". At $\theta=\theta_{\text{old}}$ its gradient is the policy gradient, because the derivative of the ratio is $\nabla\pi_\theta/\pi_{\text{old}}=\nabla\log\pi_\theta$ there.

What is missing in it? The performance-difference lemma of Chapter 27 says that the exact improvement is the mean advantage in the states that the *new* policy visits. The surrogate corrects the actions, but it takes the *states* of the old policy. As long as the two policies are close, they visit nearly the same states, and the error is small. "The improvement bound behind TRPO" below makes this precise.

*The step.* The direction is $F^{-1}g$. A network with a million weights has a Fisher matrix with $10^{12}$ entries. We cannot store it. But we can calculate $Fv$ for any vector $v$ without it. The mean KL divergence $k(\theta)$ has the second derivative $F$ at the old policy. So calculate its gradient, form the number $\nabla k\cdot v$, and differentiate once more. The result is $Fv$, for about the price of two ordinary backward passes.

The **conjugate gradient** method solves $Fx=g$ using only such products. It improves $x$ step by step, and the search directions are chosen so that no step destroys the progress of the earlier ones (Chapter 5). In exact arithmetic it finishes after at most as many steps as there are different eigenvalues. In practice one makes about ten steps, although the result is then only approximate. A small multiple of $v$ is added to $Fv$, the *damping*, because the estimated $F$ may have directions without any curvature.

*The check.* The length $\sqrt{2\epsilon/(x^\top Fx)}$ rests on the quadratic approximation. So TRPO tries the full step, measures the *true* KL divergence and the surrogate, and halves the step until the divergence is within the budget and the surrogate has improved. This is a **line search**.

```python
# One TRPO update after another: conjugate gradients, KL budget, line search.
import numpy as np
import torch
torch.set_num_threads(2)
torch.manual_seed(0)
D = torch.float64
S_, A_, g_ = 40, 4, 0.9
gen = np.random.default_rng(3)
P_ = torch.tensor(gen.dirichlet(np.full(S_, 0.05), size=(S_, A_)))
R_ = torch.tensor(gen.uniform(size=(S_, A_)))
features = torch.randn(S_, 8, dtype=D)          # the policy sees 8 numbers per state
net = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(),
                          torch.nn.Linear(16, A_)).double()
weights = list(net.parameters())

def exact(pi):
    """Value of a uniform start, advantages and normalised visits."""
    M = torch.eye(S_, dtype=D) - g_ * torch.einsum("sa,sat->st", pi, P_)
    V = torch.linalg.solve(M, (pi * R_).sum(1))
    d = torch.linalg.solve(M.T, torch.full((S_,), (1 - g_) / S_, dtype=D))
    return V.mean(), R_ + g_ * P_ @ V - V[:, None], d

def flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])

def mean_kl(d, old, new_log):
    return (d[:, None] * old * (old.log() - new_log)).sum()

def fisher_times(v, d, old, damping=1e-3):
    """F v without ever building F: differentiate (gradient of KL) . v."""
    k = mean_kl(d, old, net(features).log_softmax(1))
    first = flat(torch.autograd.grad(k, weights, create_graph=True))
    second = flat(torch.autograd.grad(first @ v, weights))
    return second + damping * v

def conjugate_gradient(times, b, steps=10):
    x, r = torch.zeros_like(b), b.clone()
    p, rr = r.clone(), r @ r
    for _ in range(steps):
        Fp = times(p)
        alpha = rr / (p @ Fp)
        x, r = x + alpha * p, r - alpha * Fp
        new = r @ r
        p, rr = r + new / rr * p, new
    return x

def quality(g, x, times):
    """Slope along x per unit of KL length, relative to the exact F^-1 g."""
    F_full = torch.stack([times(e) for e in torch.eye(len(g), dtype=D)])
    best = torch.sqrt(g @ torch.linalg.solve(F_full, g))
    along = lambda v: (g @ v / torch.sqrt(v @ F_full @ v) / best).item()
    return along(x), along(g)

def trpo_step(budget=0.02, inspect=False):
    old = net(features).softmax(1).detach()
    J, adv, d = exact(old)
    def surrogate():
        return (d[:, None] * net(features).softmax(1) * adv).sum() / (1 - g_)
    g = flat(torch.autograd.grad(surrogate(), weights))
    times = lambda v: fisher_times(v, d, old)
    x = conjugate_gradient(times, g)
    seen = quality(g, x, times) if inspect else None
    full = torch.sqrt(2 * budget / (x @ times(x))) * x
    start = flat(weights).detach().clone()
    for tries in range(10):
        torch.nn.utils.vector_to_parameters(start + 0.5 ** tries * full, weights)
        with torch.no_grad():
            k, gain = mean_kl(d, old, net(features).log_softmax(1)), surrogate()
        if k <= budget and gain > 0:
            break
    else:
        torch.nn.utils.vector_to_parameters(start, weights)
    new = exact(net(features).softmax(1).detach())[0]
    return J, new, gain, k, tries, seen

Q_ = torch.zeros(S_, A_, dtype=D)
for _ in range(500):
    Q_ = R_ + g_ * P_ @ Q_.amax(1)
print("best possible value %.3f" % Q_.amax(1).mean())
for k in range(1, 41):
    show = k in (1, 2, 3, 10, 20, 40)
    J, new, gain, used, tries, seen = trpo_step(inspect=show)
    if show:
        print("update %2d: value %.3f -> %.3f, promised gain %.3f, KL %.4f, "
              "halvings %d, slope: CG %.2f, plain gradient %.2f"
              % (k, J, new, gain, used, tries, *seen))
```

The task is a random decision process with 40 states and 4 actions. The policy is a small network that sees 8 numbers per state. The values are calculated exactly, so the program shows the behaviour of the method without sampling noise.

| update | value before | after | improvement promised by the surrogate | KL used (budget 0.02) | halvings | quality of the CG direction | of the plain gradient |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.204 | 5.357 | 0.153 | 0.0050 | 1 | 0.96 | 0.62 |
| 2 | 5.357 | 5.595 | 0.239 | 0.0073 | 1 | 0.96 | 0.59 |
| 3 | 5.595 | 5.826 | 0.232 | 0.0060 | 1 | 0.96 | 0.55 |
| 10 | 7.192 | 7.471 | 0.281 | 0.0188 | 0 | 0.96 | 0.44 |
| 20 | 8.311 | 8.314 | 0.003 | 0.0032 | 1 | 0.90 | 0.33 |
| 40 | 8.331 | 8.332 | 0.000 | 0.0005 | 2 | 1.00 | 0.27 |

The best possible value is 8.337. The promised improvement agrees with the true one to two digits. The "quality" of a direction is the improvement per unit of KL length, compared with the exact $F^{-1}g$. Ten steps of conjugate gradients reach 0.96, far more than the plain gradient, although they do not solve the system. The line search is needed: in five of the six rows the full step was rejected and had to be halved.

TRPO is reliable. Its weaknesses are practical. It needs second derivatives and a line search over the whole batch. It fits badly with dropout and with networks whose layers are shared by actor and critic. And it makes just one step per batch.

## Proximal policy optimization

### The clipped objective

PPO (Schulman et al., 2017) asks: can ordinary gradient steps with Adam do the same job? We want to make many small steps on the same batch, because the batch was expensive. The danger is that the policy runs away from the data. The idea is to change the objective so that running away *does not pay*.

Write $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$ for the **ratio**. (It has nothing to do with the reward $r_{t+1}$. The letter is customary.) At the beginning of an update all ratios are 1. The objective is

```math
L^{\text{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big],
```

Here $\hat A_t$ is the estimated advantage of the recorded action at step $t$, and $\mathbb E_t$ averages over steps in the batch collected with the old policy. The operation $\mathrm{clip}(x,l,u)$ replaces $x$ by the nearest number between $l$ and $u$. The number $\epsilon$ is typically 0.1 to 0.2.

Go through the two signs. Let $\hat A_t=+2$ and $\epsilon=0.2$. The action was good, so the objective grows with the ratio. At $r=1.1$ it is $\min(2.2,2.2)=2.2$. At $r=1.5$ it is $\min(3,2.4)=2.4$, and it remains 2.4 for all larger ratios. There is no reward for making the action even more likely on the evidence of this one batch. At $r=0.5$, where the policy moved the wrong way, it is $\min(1,1.6)=1$. The smaller number is the unclipped one, so the gradient is alive and corrects the error.

Now $\hat A_t=-2$. The action was bad. At $r=0.9$ the objective is −1.8, and it grows if the ratio falls. At $r=0.5$ it is $\min(-1,-1.6)=-1.6$, flat. At $r=1.5$, the wrong direction, it is $\min(-3,-2.4)=-3$, and the gradient is alive.

### PPO clipping is a local surrogate, not a hard trust region

The complete answer to the question "when is the gradient zero?" is this table.

| | $r< 1-\epsilon$ | $1-\epsilon< r< 1+\epsilon$ | $r>1+\epsilon$ |
|---|---|---|---|
| $\hat A>0$ | $\hat A$ | $\hat A$ | 0 |
| $\hat A< 0$ | 0 | $\hat A$ | $\hat A$ |

The entries are the derivatives of the objective with respect to the ratio. At the corners the function has a kink and no unique derivative. With respect to the parameters the gradient is $r\hat A\nabla\log\pi_\theta$ where the table is not zero. So the clip cuts *gains* and never *losses*. This is why the minimum is there. The objective is a pessimistic one: it never exceeds the unclipped surrogate.

What the clip does *not* do is limit the ratio. A flat objective means that this sample stops pushing. But the parameters are shared. The other samples go on pushing, and they move the ratio of the clipped sample too. Also, the last push may have carried it far beyond the border before the gradient vanished, and momentum in Adam continues the movement. Nothing pulls it back.

*By hand.* Two actions, $\pi_{\text{old}}(A)=0.1$. After some steps $\pi(A)=0.13$. For a sample of A with a positive advantage the ratio is 1.3, and it is clipped. A sample of B with a negative advantage has the ratio $0.87/0.9=0.967$. It is not clipped and pushes B further down. But the two probabilities sum to one, so A goes up with every such push. B reaches its own border only at $0.9\cdot0.8=0.72$. Then $\pi(A)=0.28$, and the ratio of A is 2.8. The rarer an action was, the larger its ratio can become.

The following program checks four entries of the table by a numerical derivative. It also checks the cancellation at $\lambda=1$ for the example with the rewards $(1,2,3)$.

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

### The clipped objective has many solutions, the penalty has one

There is a further surprise. Take one state with three actions, old probabilities $(0.3,0.4,0.3)$ and advantages $(1,0,-1)$. Let the new policy be $(0.36,0.40,0.24)$. The ratios are 1.2, 1 and 0.8, and the clipped objective is $0.3\cdot1.2-0.3\cdot0.8=0.12$. Now let it be $(0.90,0.09,0.01)$. The first ratio is 3 and counts as 1.2, the third is 0.03 and counts as 0.8. The objective is again 0.12. For the clipped objective, the careful and the wild policy are *equally good*. It does not forbid the large change. It is only indifferent to it. That PPO stays near the old policy in practice comes from the way of the optimization: it starts at the old policy, and the push ends when the border is reached. Learning rate and number of epochs are therefore a part of the trust region.

The other version of PPO has a penalty instead of the clip. It maximizes

```math
\mathbb E_t\big[r_t(\theta)\hat A_t\big]-\beta\thinspace\mathbb E_s\big[D_{\mathrm{KL}}(\pi_{\text{old}}\Vert\pi_\theta)\big].
```

Here every step away costs something, and there is exactly one best policy in each state. If we take the divergence in the other direction, $D_{\mathrm{KL}}(\pi\Vert\pi_{\text{old}})$, we can write it down. For each action, the derivative of $\sum_a\pi(a)A(a)-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{old}}(a)}$ must equal a common number, the multiplier for "the probabilities sum to one": $A(a)-\beta\log\frac{\pi(a)}{\pi_{\text{old}}(a)}-\beta=\text{const}$. Solving for $\pi(a)$,

```math
\pi(a)\propto\pi_{\text{old}}(a)\thinspace e^{A(a)/\beta}.
```

A small $\beta$ trusts the advantages, a large $\beta$ trusts the old policy. This formula appears everywhere: in the natural gradient of a table policy (below), in SAC, in advantage-weighted regression, and in the theory of RLHF (Chapters 30 and 36).

How does one choose $\beta$? The right value depends on the scale of the advantages, so PPO adjusts it. Fix a target for the divergence. After each update, measure it. If it is more than 1.5 times the target, double $\beta$. If it is less than the target divided by 1.5, halve $\beta$.

```python
# One state, three actions: the KL penalty has one solution, the clip has many.
import numpy as np

old = np.array([0.3, 0.4, 0.3])
A = np.array([1.0, 0.0, -1.0])                 # mean under the old policy: 0

def soft(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def kl_of(p, q):
    return (p * np.log(p / q)).sum()

def clipped(new, eps=0.2):
    r = new / old
    return (old * np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A)).sum()

for name, new in (("small", [0.36, 0.40, 0.24]), ("large", [0.90, 0.09, 0.01])):
    new = np.array(new)
    print("%s change: clipped objective %.3f, true gain %.3f, KL %.3f"
          % (name, clipped(new), new @ A, kl_of(old, new)))

# Penalty in the other direction, KL(new || old): solution old * exp(A / beta).
for beta in (5.0, 1.0, 0.2):
    best = old * np.exp(A / beta)
    best /= best.sum()
    print("beta %.1f: new policy %s, gain %.3f, KL(new||old) %.3f"
          % (beta, np.round(best, 3), best @ A, kl_of(best, old)))

# PPO with an adaptive penalty: 100 gradient steps per round, then adjust beta.
def round_with_penalty(theta, beta, steps=100):
    start = soft(theta)
    for _ in range(steps):
        p = soft(theta)
        slope = p * (A - p @ A) - beta * (p - start)      # KL(old || new) penalty
        theta = theta + 2.0 / (1 + beta) * slope
    return theta, kl_of(start, soft(theta))

for beta0 in (0.05, 30.0):
    theta, beta, target, row = np.log(old), beta0, 0.02, []
    for k in range(8):
        theta, used = round_with_penalty(theta, beta)
        row.append("%.2g:%.4f" % (beta, used))
        beta = beta * 2 if used > 1.5 * target else (
            beta / 2 if used < target / 1.5 else beta)
    print("start beta %-5g rounds beta:KL  " % beta0 + "  ".join(row))
```

| start $\beta$ | divergence in the first rounds, target 0.02 |
|---:|---|
| 0.05 | 1.96, 0.032, 0.0007, … |
| 30 | 0.0003, 0.0013, 0.0052, 0.019, 0.017, … |

Too large a $\beta$ costs a few rounds. Too small a $\beta$ allows one step with a divergence of 1.96, a hundred times the target. Here the control reacts, but it reacts *after* the damage. In this one-state toy the policy had already found the best action. In a real task it would now collect bad data. This asymmetry is a reason to start with a large $\beta$. The clip needs no such control, which is one reason for its popularity.

### The full algorithm

One iteration of PPO goes as follows. First, the present policy acts in $N$ parallel environments for $T$ steps each. No gradients are recorded. The program stores the states, the actions as they came out of the distribution, the rewards, the two flags for the ends, any action masks, the values of the critic, and the logarithm of the probability of each action. Second, it calculates the advantages with GAE, backwards along the time axis of each environment, and the targets $\hat G_t=\hat A_t+V_{\text{old}}(s_t)$. Both are now fixed numbers and are not calculated again during this update. Third, it goes $K$ times through the $NT$ samples, typically 3 to 10 times, each time in a new random order and in small batches, and minimizes

```math
\mathcal{L}=-L^{\text{CLIP}}+c_v\thinspace \mathbb E_t\big[(V_\phi(s_t)-\hat G_t)^2\big]-c_e\thinspace \mathbb{E}_t\big[\mathcal{H}(\pi_\theta(\cdot\mid s_t))\big].
```

The three terms train the actor, train the critic, and keep the policy random. The weight $c_v$ is often 0.5. Fourth, the batch is thrown away, and everything begins again with the new policy.

In the language of Chapter 27 this is generalized policy iteration. The critic makes the values fit the policy, and the clipped steps make the policy a little greedier.

Two details about the ratio. It is calculated as $\exp(\log\pi_\theta-\log\pi_{\text{old}})$, because products of many small probabilities would be rounded to zero. And $\log\pi_{\text{old}}$ must be the number stored during acting. If it is recalculated with the present parameters, every ratio is 1, the clip never acts, and the program makes many plain policy-gradient steps on old data. This bug gives no error message.

**One update by hand.** At low battery the old policy charges with probability 0.5. A sample "charge" has the advantage $+2$, a sample "deliver" −2. Let one gradient step on the logit have the size 0.3. The derivative of the mean objective is $\frac12\big(2\cdot0.5+(-2)\cdot(-0.5)\big)=1$ at ratio 1, so $\theta=0.3$ and $q=0.574$. The ratios are 1.149 and 0.851. Both are inside $(0.8,1.2)$. The second step uses the present scores 0.426 and −0.574: $\frac12\big(1.149\cdot2\cdot0.426+0.851\cdot2\cdot0.574\big)=0.978$. So $\theta=0.593$, $q=0.644$, and the ratios are 1.288 and 0.712. Both are outside, on the favourable side. From the third step on, the gradient is zero. The batch has given what it can give, and the probability went from 0.5 to 0.644, not to 0.6, where the ratio would be 1.2: the last step jumped over the border.

### Details of the usual implementation

The programs that people use contain many small additions. Huang et al. (2022) list 37 of them for the reference implementation. Engstrom et al. (2020) found that such additions, and not the clip, explain most of the gain of PPO over TRPO in their experiments. Here are the important ones, each with its reason.

**Advantage normalization.** In each small batch, subtract the mean of the advantages and divide by their standard deviation. The size of the gradient then no longer depends on the scale of the rewards, so the same learning rate works for many tasks. It is not a harmless operation. Subtracting the batch mean acts as one more baseline. Dividing by the spread changes the relative weight of the batches: a batch in which nothing interesting happened, with advantages of $\pm0.001$ from pure noise, is blown up to $\pm1$. If a small batch has only one sample, the spread is zero. And in a batch with one lucky sample, the others get a negative sign, even if they were good.

**Observation normalization.** Inputs such as metres, radians and speeds have different sizes. A running mean and a running spread are kept for each input, and the network sees $(x-m)/s$, often cut to $[-10,10]$. The statistics are part of the policy. They must be saved with it, used in the same way when testing, and not change between acting and updating. If they change in between, the ratio is not 1 at the beginning.

**Reward scaling.** The rewards are divided by a running estimate of the spread of the discounted return. This keeps the targets of the critic at a size that a network learns well. The mean is not subtracted, because a constant per step would change the task if episodes can end.

**Value clipping.** Some programs clip the critic like the actor. The loss is the larger of $(V_\phi-\hat G)^2$ and $(V_{\text{clip}}-\hat G)^2$, where $V_{\text{clip}}$ is $V_{\text{old}}$ plus the change cut to $\pm\epsilon$. If the prediction has moved by more than $\epsilon$ towards the target, the second term is the larger one and constant, so the gradient is zero. The critic may thus change by about $\epsilon$ per update. But unlike a ratio, a value has a *unit*. With returns of size 100 and $\epsilon=0.2$ the critic would need hundreds of updates to learn anything. There is no theory behind this detail, and the experiment below shows what it can do.

**Learning rate and optimizer.** The learning rate usually falls linearly to zero. Large steps are useful at the beginning, and at the end the policy should settle. The constant in the denominator of Adam is often $10^{-5}$ and not $10^{-8}$. The common gradient of all parameters is cut to a length of about 0.5, so that one strange batch cannot cause a giant step.

**Initialization.** The last layer of the actor starts with very small weights. Then the first policy is nearly uniform, or has the mean 0, in every state. A random policy with strong preferences would have to unlearn them.

**Early stopping.** After each epoch, or after each small batch, one estimates the KL divergence between the old and the present policy. If it exceeds a limit, such as 0.02, the remaining epochs are skipped. This is a real, if crude, brake.

**How many environments, how long, how often?** The batch has $N\cdot T$ samples. More environments give more varied data. Longer pieces give returns that depend less on the critic. More epochs squeeze more out of the batch but move the policy further away from it. Mayor et al. (2025) studied these choices for PPO and report that larger batches increased the final performance in many settings, and that more environments were more effective than longer pieces. If thousands of environments start at the same moment, all are in the same phase of the task. Bharthulwar et al. (2025) show that starting them at different phases helps when the pieces are short.

## Does it matter? An honest experiment with PPO

There are strong opinions about every detail of PPO. We test them. The program below trains small networks on two tasks. In *pole*, a cart moves left or right to balance a pole. Each step brings 1, and the episode ends when the pole falls. In *swing*, a motor that is too weak must swing a pendulum up and hold it there. The action is a continuous torque. The reward is negative, minus the squared angle and small costs for speed and torque. This task never ends by itself. In both, the recording is cut after 200 steps.

To be fair, we follow four rules. *Every version gets its own learning rate.* It is the best of five values from 0.0003 to 0.03, chosen with 8 agents (for one epoch we also tried 0.1). *The comparison uses other random numbers* and 16 new agents. *The score is measured afterwards*, with fresh episodes from the start: up to 500 steps for the pole, 200 for the swing. *Every version sees the same number of steps*, 40,960 for the pole and 81,920 for the swing.

The program trains all agents side by side. The weights of the $K$ networks are stored in one array with $K$ layers, so one matrix operation serves all of them. The agents do not influence each other. The optimizer Adam works on each number separately, the limit for the gradient is calculated per agent, and each agent has its own mini-batches.

```python
# A small PPO with switches: many independent agents are trained side by side.
import math
import numpy as np
import torch
torch.set_num_threads(1)                        # small arrays: one thread is faster

class Pole:
    """Balance a pole on a cart; +1 per step, the episode may end by falling."""
    obs, act, discrete, limit, scale, judged = 4, 2, True, 200, 1.0, 500
    def start(self, n):
        return torch.rand(n, 4) * 0.1 - 0.05
    def step(self, s, a):
        x, v, th, w = s.unbind(1)
        force = 20.0 * a - 10.0
        cos, sin = th.cos(), th.sin()
        push = (force + 0.05 * w ** 2 * sin) / 1.1
        turn = (9.8 * sin - cos * push) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1))
        accel = push - 0.05 * turn * cos / 1.1
        new = torch.stack([x + 0.02 * v, v + 0.02 * accel,
                           th + 0.02 * w, w + 0.02 * turn], 1)
        fell = (new[:, 0].abs() > 2.4) | (new[:, 2].abs() > 0.21)
        return new, torch.ones(len(s)), fell
    def see(self, s):
        return s

class Swing:
    """Swing a pendulum up and hold it; continuous torque, it never ends by itself."""
    obs, act, discrete, limit, scale, judged = 3, 1, False, 200, 0.1, 200
    def start(self, n):
        return (torch.rand(n, 2) * 2 - 1) * torch.tensor([math.pi, 1.0])
    def step(self, s, a):
        th, w = s.unbind(1)
        u = 2.0 * a.clamp(-1, 1)
        angle = (th + math.pi) % (2 * math.pi) - math.pi
        cost = angle ** 2 + 0.1 * w ** 2 + 0.001 * u ** 2
        w = (w + (15.0 * th.sin() + 3.0 * u) * 0.05).clamp(-8, 8)
        return torch.stack([th + 0.05 * w, w], 1), -cost, torch.zeros(len(s)) > 0
    def see(self, s):
        return torch.stack([s[:, 0].cos(), s[:, 0].sin(), s[:, 1] / 4], 1)

class Nets:
    """K separate actors (or critics) with two hidden layers, stored in one array."""
    def __init__(self, K, sizes, last):
        self.p = []
        for i, (m, n) in enumerate(zip(sizes, sizes[1:])):
            gain = last if i == len(sizes) - 2 else math.sqrt(2)
            w = torch.stack([torch.nn.init.orthogonal_(torch.empty(m, n), gain)
                             for _ in range(K)])
            self.p += [w, torch.zeros(K, 1, n)]
    def __call__(self, x):                         # x: agents x batch x features
        for i in range(0, len(self.p), 2):
            x = torch.baddbmm(self.p[i + 1], x, self.p[i])
            x = x.tanh() if i < len(self.p) - 2 else x
        return x

def log_prob_entropy(out, a, task, log_std):
    if task.discrete:
        lp = out.log_softmax(-1)
        return lp.gather(-1, a.long()[..., None])[..., 0], -(lp.exp() * lp).sum(-1)
    z = (a - out[..., 0]) / log_std.exp()
    lp = -0.5 * z ** 2 - log_std - 0.5 * math.log(2 * math.pi)
    return lp, (log_std + 0.5 * math.log(2 * math.pi * math.e)).expand_as(lp)

def draw(actor, x, task, log_std):
    out = actor(x)
    if task.discrete:
        return (out[..., 1] - out[..., 0]).sigmoid().bernoulli()
    return out[..., 0] + log_std.exp() * torch.randn(out.shape[:-1])

def train(task, lr, seed, K=8, updates=40, T=128, N=16, clip=0.2, epochs=10,
          norm=True, lam=0.95, value_clip=False, limit_is_end=False, gamma=0.99,
          max_kl=None):
    """Final score of K agents (fresh episodes) and the curves for the dashboard."""
    torch.manual_seed(seed)
    actor = Nets(K, (task.obs, 32, 32, task.act), 0.01)
    critic = Nets(K, (task.obs, 32, 32, 1), 1.0)
    log_std = torch.full((K, 1), -0.5)
    params = actor.p + critic.p + ([] if task.discrete else [log_std])
    for p in params:
        p.requires_grad_()
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    s = task.start(K * N)
    clock = torch.randint(task.limit, (K * N,))
    log = []
    for update in range(updates):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - update / updates)
        X, X2, A, Rw, Te, Tr = [], [], [], [], [], []
        with torch.no_grad():
            for t in range(T):
                x = task.see(s)
                a = draw(actor, x.view(K, N, -1), task, log_std)
                s2, r, end = task.step(s, a.reshape(-1))
                clock += 1
                cut = (clock >= task.limit) & ~end
                for box, item in zip((X, X2, A, Rw, Te, Tr),
                                     (x, task.see(s2), a, r * task.scale, end, cut)):
                    box.append(item.view(K, N, -1))
                done = end | cut
                clock = torch.where(done, 0, clock)
                s = torch.where(done[:, None], task.start(K * N), s2)
            X, X2, A, Rw, Te, Tr = (torch.stack(b, 1).float()
                                    for b in (X, X2, A, Rw, Te, Tr))
            A, Rw, Te, Tr = A[..., 0], Rw[..., 0], Te[..., 0], Tr[..., 0]
            flat = X.view(K, T * N, -1)
            old_v = critic(flat).view(K, T, N)
            next_v = critic(X2.view(K, T * N, -1)).view(K, T, N)
            ended = (Te + Tr).clamp(max=1)
            stop = ended if limit_is_end else Te
            delta = Rw + gamma * (1 - stop) * next_v - old_v
            adv, later = torch.zeros_like(delta), torch.zeros(K, N)
            for t in reversed(range(T)):
                later = delta[:, t] + gamma * lam * (1 - ended[:, t]) * later
                adv[:, t] = later
            target = (adv + old_v).view(K, -1)
            old_v, adv, A = old_v.view(K, -1), adv.view(K, -1), A.view(K, -1)
            old_lp = log_prob_entropy(actor(flat), A, task, log_std)[0]
        go = torch.ones(K, 1)
        for epoch in range(epochs):
            order = torch.rand(K, T * N).argsort(1)
            for idx in order.split(256, dim=1):
                pick = lambda b: b.gather(1, idx)
                xs = flat.gather(1, idx[..., None].expand(-1, -1, task.obs))
                lp, ent = log_prob_entropy(actor(xs), pick(A), task, log_std)
                ratio, a = (lp - pick(old_lp)).exp(), pick(adv)
                if norm:
                    a = (a - a.mean(1, True)) / (a.std(1, keepdim=True) + 1e-8)
                gain = ratio * a
                if clip:
                    gain = torch.min(gain, ratio.clamp(1 - clip, 1 + clip) * a)
                v, y = critic(xs)[..., 0], pick(target)
                bad = (v - y) ** 2
                if value_clip:
                    near = pick(old_v) + (v - pick(old_v)).clamp(-0.2, 0.2)
                    bad = torch.max(bad, (near - y) ** 2)
                loss = -(gain * go).mean(1) + 0.5 * bad.mean(1)
                loss = loss - (0.01 * ent * go).mean(1) * task.discrete
                opt.zero_grad()
                loss.sum().backward()
                size = sum((p.grad ** 2).flatten(1).sum(1) for p in params).sqrt()
                for p in params:                   # each agent has its own limit 0.5
                    f = (0.5 / (size + 1e-6)).clamp(max=1)
                    p.grad *= f.view(-1, *[1] * (p.dim() - 1))
                opt.step()
            if max_kl:
                with torch.no_grad():
                    d = log_prob_entropy(actor(flat), A, task, log_std)[0] - old_lp
                    go = go * ((d.exp() - 1 - d).mean(1, True) < max_kl)
        with torch.no_grad():
            lp, ent = log_prob_entropy(actor(flat), A, task, log_std)
            d = lp - old_lp
            ev = 1 - (target - critic(flat)[..., 0]).var(1) / target.var(1)
            log.append(torch.stack([(d.exp() - 1 - d).mean(1), d.exp().amax(1),
                                    ((d.exp() - 1).abs() > 0.2).float().mean(1),
                                    ent.mean(1), ev]))
    with torch.no_grad():                          # judge the final policies
        s = task.start(K * N)
        score, alive = torch.zeros(K * N), torch.ones(K * N)
        for t in range(task.judged):
            a = draw(actor, task.see(s).view(K, N, -1), task, log_std)
            s, r, end = task.step(s, a.reshape(-1))
            score += r * alive
            alive = alive * (~end)
    return score.view(K, N).mean(1).numpy(), torch.stack(log).numpy()
```

```python
# Learning rate per version: best of five on other random numbers (8 agents each).
VERSIONS = {"standard": ({}, 1e-2, 3e-3),
            "no advantage normalisation": (dict(norm=False), 1e-2, 1e-2),
            "lambda 1": (dict(lam=1.0), 1e-2, 1e-2),
            "lambda 0": (dict(lam=0.0), 3e-2, 3e-3),
            "30 epochs": (dict(epochs=30), 3e-3, 3e-3),
            "3 epochs": (dict(epochs=3), 3e-2, 3e-2),
            "1 epoch": (dict(epochs=1), 1e-1, 1e-1),
            "limit treated as end": (dict(limit_is_end=True), 3e-3, 1e-2),
            "value clipping 0.2": (dict(value_clip=True), 1e-3, 3e-3),
            "no clip": (dict(clip=None), 1e-3, 1e-3),
            "no clip, 3 epochs": (dict(clip=None, epochs=3), 3e-3, 1e-2),
            "no clip, stop at KL 0.02": (dict(clip=None, max_kl=0.02), 3e-3, 3e-3)}
FULL = False                                       # True: all rows of the table
SHORT = (("pole", "standard"), ("pole", "no clip"), ("pole", "value clipping 0.2"),
         ("swing", "standard"), ("swing", "limit treated as end"))
TASKS = (("pole", Pole(), 20), ("swing", Swing(), 40))
for k, (name, task, updates) in enumerate(TASKS):
    for version, (options, *rates) in VERSIONS.items():
        if not FULL and (name, version) not in SHORT:
            continue
        final, log = train(task, rates[k], seed=2, K=16, updates=updates, **options)
        kl, top, share, ent, ev = np.median(log, 2).mean(0)
        print("%-5s %-26s score %7.1f +- %5.1f, worst %6.0f, KL %.4f, "
              "largest ratio %.1f, outside %.2f"
              % (name, version, final.mean(), final.std(ddof=1) / 4, final.min(),
                 kl, top, share))
```

With `FULL = False` the second part runs five of the rows, which took about a minute on our computer. With `FULL = True` it runs all of them in three to four minutes.

| version | pole: mean steps (best 500) | pole: worst agent | swing: mean return | swing: worst agent |
|---|---:|---:|---:|---:|
| standard: clip 0.2, 10 epochs, $\lambda=0.95$ | 499 ± 1 | 484 | −167 ± 7 | −201 |
| no advantage normalization | 442 ± 11 | 349 | **−154 ± 6** | −190 |
| $\lambda=1$ | 496 ± 3 | 461 | −233 ± 30 | −658 |
| $\lambda=0$ | 231 ± 34 | 102 | −234 ± 43 | −843 |
| 30 epochs | 500 ± 0 | 492 | −167 ± 5 | −215 |
| 3 epochs | 498 ± 1 | 486 | −245 ± 14 | −355 |
| 1 epoch | 236 ± 41 | 9 | −817 ± 117 | −1,425 |
| time limit treated as the end | 472 ± 12 | 316 | −754 ± 80 | −1,289 |
| value clipping 0.2 | 261 ± 17 | 182 | −540 ± 51 | −978 |
| no clip | 329 ± 29 | 129 | −1,282 ± 51 | −1,545 |
| no clip, 3 epochs | 287 ± 23 | 166 | −1,167 ± 67 | −1,623 |
| no clip, stop when KL exceeds 0.02 | 458 ± 20 | 240 | −980 ± 47 | −1,346 |

The plus-minus is the standard error over 16 agents. An untrained policy keeps the pole up for about 20 steps and gets about −1,200 on the swing.

What do we learn? Let us go from the clear results to the unclear ones.

*Reusing the batch is the largest gain.* One epoch, which is close to A2C with mini-batches, reaches half of the pole score with the same data, even with its best learning rate. Between 10 and 30 epochs there is no visible difference, once the learning rate is adjusted.

*The clip matters, when the batch is reused.* Without it, the swing is not learned at any of the learning rates. Engstrom et al. found that the clip explains little of the gain over TRPO. This need not be a contradiction. TRPO has another brake, and our program without the clip has none. Tasks and details differ too. The dashboard shows what happens: for the swing, the median over the agents of the largest ratio, averaged over the updates, was 8.3 without and 1.7 with the clip.

*A wrong flag at the time limit is a disaster in one task and a small loss in the other.* In the swing, the values are negative. Our explanation, which we did not test separately, is this. "The end" with value 0 looks like a gift to an agent with a hanging pendulum. It arrives at a moment that the state does not show, so the critic learns a mixture and the actor is praised for whatever it did last. In the pole task the loss is small.

*Value clipping hurts badly in both tasks.* The limit was 0.2. The values in these tasks can reach a size of about 100, so a limit of 0.2 per update nearly stops the critic. The explained variance shows it, 0.07 for the pole against 0.57 for the standard version. With rewards scaled to small numbers it might be harmless. Published comparisons do not show a reliable benefit either.

*Advantage normalization is not a law.* It helps in the pole task and not in the swing. There, the version without it has the best mean of the whole table. The difference of 14 to the standard is only about 1.4 of its own standard errors, so we may not call it better. We may say that we saw no benefit.

*The best value of the GAE parameter depends on the task.* $\lambda=0$ fails for the pole. A plausible reason is that every reward is 1, so only the fall carries news, and with $\lambda=0$ this news must first pass through a critic that is still poor. For the swing, $\lambda=0$ and $\lambda=1$ are similar, and 0.95 is better than both.

And what do we *not* learn? Two small tasks and tiny networks do not rank methods for robots or language models. We tuned one number per version. For one epoch, for three epochs and for $\lambda=0$ on the pole the best learning rate was the largest one that we tried, so these versions might still gain from a larger one. A version without the clip but with a finer KL control, for example, might do much better, since ours looks at the divergence only after a whole epoch. With 16 agents, differences of one or two standard errors mean nothing. The point is the procedure. Each version had its fair chance, and the usual story turned out to be right in some places and not in others.

## Finding errors

### What to write into the log

A PPO run that does not learn rarely crashes. It just produces a flat curve. These numbers tell more than the return.

**KL divergence between the policies before and after the update.** It is estimated from the samples. Let $r$ be the ratio, new over old. The mean of $-\log r$ over old samples is the divergence, but it is noisy and can be negative. Better is the mean of $(r-1)-\log r$. Each term is at least zero, because $\log r\le r-1$. (A third estimate, the mean of $\frac12(\log r)^2$, has as little noise, but its mean is only approximately right. Chapter 152 compares the three.) The added part has the mean zero, since $\sum_a\pi_{\text{old}}(a)\frac{\pi(a)}{\pi_{\text{old}}(a)}=\sum_a\pi(a)=1$. One condition is hidden here. The new policy must not use actions that had the old probability zero. Take old probabilities $(1,0)$ and new ones $(\frac12,\frac12)$. Only the first action is ever sampled, with $r=\frac12$. The estimate says $-\frac12+\log2=0.19$ however many samples we take, while the true divergence is $\log2=0.69$. The usual cause is an action mask that changed.

**Clip fraction**, the share of samples whose ratio is outside $[1-\epsilon,1+\epsilon]$. **The largest ratio.** Both show whether the steps are too large. If the clip fraction is zero all the time, the steps are too small, or the ratios are always 1 because of a bug.

**Entropy.** It should fall slowly. **Explained variance** of the critic, $1-\mathrm{Var}(\hat G-V)/\mathrm{Var}(\hat G)$. It is 1 for a perfect critic and 0 for one that says the same in all states. A small value loss is no proof of a good critic. If all returns in the batch are nearly equal, the loss is small for any critic with the right mean. And the measure cannot see an error that is shared by predictions and targets, as Chapter 27 shows for time limits.

**Length of the gradient, length of the episodes, and the share of terminated and truncated ones.** In a distributed system also **the age of the data**, that is, how many versions of the policy lie between acting and learning. Age and divergence are different things. Five small updates can change less than one large one.

Typical healthy values are a KL divergence of 0.003 to 0.02 per update and a clip fraction of 0.05 to 0.2. These are rules of thumb. Our standard version had 0.007 and 0.10.

### The test before the first step

The best test of a PPO program costs nothing. Before the first gradient step, the policy has not changed. So *every ratio must be exactly 1*, up to rounding. Whatever deviates points to a difference between the calculation during acting and the calculation during learning. The next program builds six versions of this comparison.

```python
# The ratio must be 1 before the first update. Six programs, one of them right.
import math
import torch
torch.manual_seed(0)
D = torch.float64

def report(name, new, old):
    r = (new - old).exp().detach()
    share = ((r - 1).abs() > 1e-6).double().mean()
    print("%-34s changed ratios %3.0f%%, smallest %.3f, largest %.3g"
          % (name, 100 * share, r.min(), r.max()))

# 1 and 2: a policy with a memory; an episode ends in the middle of the piece.
steps, envs, size = 20, 64, 16
gru, head = torch.nn.GRUCell(3, size).double(), torch.nn.Linear(size, 5).double()
seen = torch.randn(steps, envs, 3, dtype=D)
first = torch.rand(steps, envs) < 0.1          # this step begins a new episode

def replay(h, use_flags):
    out = []
    for t in range(steps):
        if use_flags:
            h = h * (~first[t])[:, None]       # a new episode starts without memory
        h = gru(seen[t], h)
        out.append(head(h))
    return torch.stack(out)

start = torch.randn(envs, size, dtype=D)       # memory from the previous piece
logits = replay(start, True)
act = torch.distributions.Categorical(logits=logits).sample()
old = torch.distributions.Categorical(logits=logits).log_prob(act).detach()

def score(l):
    return torch.distributions.Categorical(logits=l).log_prob(act)

report("replay with start memory and ends", score(replay(start, True)), old)
report("memory not reset at the end", score(replay(start, False)), old)
report("memory started from zero", score(replay(0 * start, True)), old)

# 3: forbidden actions were masked when acting, but not in the update.
allowed = torch.rand(steps, envs, 5) < 0.6
allowed[..., 0] = True
masked = logits.masked_fill(~allowed, -torch.inf)
act = torch.distributions.Categorical(logits=masked).sample()
report("mask missing in the update", score(logits), score(masked).detach())

# 4 and 5: a squashed action, stored in single precision or without its latent u.
mu, sigma = torch.zeros(20_000, dtype=D), 2.0
normal = torch.distributions.Normal(mu, sigma)
u = normal.sample()
def squashed(u):
    jac = 2 * (math.log(2) - u - torch.nn.functional.softplus(-2 * u))
    return normal.log_prob(u) - jac
back = torch.atanh(u.tanh().float().clamp(-1 + 1e-6, 1 - 1e-6)).double()
report("tanh undone from stored actions", squashed(back), squashed(u))
clip = u.clamp(-1, 1)
report("density of the clipped action", normal.log_prob(clip), normal.log_prob(u))

# A shape error that no ratio reveals: (n,) times (n, 1) is an n x n table.
ratio, adv = torch.rand(256) + 0.5, torch.randn(256, 1)
adv = (adv - adv.mean()) / adv.std()
print("right mean %.4f, silent (256, 256) mean %.1e"
      % ((ratio * adv[:, 0]).mean(), (ratio * adv).mean()))
```

| what is different in the update | samples with a wrong ratio | smallest | largest |
|---|---:|---:|---:|
| nothing: memory and ends as in acting | 0% | 1 | 1 |
| memory of the policy not reset at an end | 65% | 0.58 | 1.49 |
| memory starts from zero instead of the stored one | 35% | 0.44 | 1.58 |
| action mask forgotten | 87% | 0.18 | 1 |
| $u$ recovered from the stored $\tanh u$ in single precision | 17% | 0.94 | 1 |
| Gaussian density of the cut action | 62% | 1 | 1,660 |

Look at the last line of the program too. The ratio has the shape `(256,)` and the advantage by mistake the shape `(256, 1)`. PyTorch multiplies every ratio with every advantage and returns a table of $256\times256$ numbers without any complaint. Its mean is the mean ratio times the mean advantage. The normalized advantages have the mean zero, so the loss is always zero up to rounding, and nothing is learned. The ratio test does not find this one. Write `assert ratio.shape == adv.shape`.

### From symptom to cause

**The entropy falls to almost zero within a few updates, and the return stops growing.** The policy became certain too early. Look at the KL divergence. If it is large, the steps are too large: lower the learning rate or the number of epochs, or stop early. If it is normal, look at the advantages. Very large rewards without normalization, or one lucky episode, can dominate. Then check the entropy weight and the initialization of the last layer.

**Ratios explode.** First do the test above. If it passes, find the samples with the largest ratios. If their old probabilities were tiny, the cause is the push through shared parameters that we saw at the clip, and fewer epochs help. For Gaussian policies look at the smallest $\sigma$. With $\sigma=0.01$ and an action at the old mean, a shift of the mean by 0.02 changes the log-probability by $0.02^2/(2\cdot0.01^2)=2$, a factor of 7.

**The critic is dead.** The explained variance stays near zero or below. Possible causes are targets of a wrong size (scale the rewards), value clipping in the wrong unit, a wrong flag at the ends, a value loss that is drowned by the policy loss in a shared network, or simply a task in which the return cannot be predicted from the state. The last cause can be found: train the critic for a long time on fresh data of a fixed policy. If it still explains nothing, information is missing in the state.

**The return rises, then collapses.** Usually one update was too large, and the data after it were bad. Keep old copies of the policy, look at the KL divergence of the update before the fall, and lower the learning rate towards the end. If collapses come late in long runs and get more frequent, the network itself may have become worse at learning. Moalla et al. (2024) observed in PPO agents that the features lose rank and that the trust region then does not prevent the collapse. Each one makes the other worse.

**Nothing learns at all.** Do not tune. Make the task easier until something must work. Give a reward that depends only on the present state and action, and set $\gamma=0$. This is a problem of one step, and PPO must solve it in seconds. Then use two steps. Then compare the gradient of the program with an exact one on a small table problem, as we did with the robot. Only after that go back to the real task.

**Practice.** In a run the clip fraction is 0.00 and the KL divergence 0.0000 in every update, but the policy loss is not zero and the entropy changes slowly. What do you suspect?

**Solution.** If the policy changes, some ratios must differ from 1. So the ratio is probably calculated with the new parameters in both places: $\log\pi_{\text{old}}$ is recalculated in each step. Print the stored log-probabilities of the first ten samples in the first and in the last epoch. They must be the same numbers. If they are, the learning rate may simply be so small that the changes are rounded away on the display.

## Policies with memory, several agents, many machines

### Recurrent policies and action masks

If the agent does not see the whole state, it needs a memory (Chapter 27). A recurrent network keeps a vector $h_t$ and updates it with each observation. During acting, the program stores the memory at the beginning of each piece. During learning, it must feed the network with pieces of consecutive steps, in the right order, beginning with the stored memory and resetting it at every end of an episode. Single steps in random order would be wrong, because the memory would not fit.

One problem remains. After the first gradient step the network has changed, and the stored $h_0$ was calculated by the old network. It is *stale*. For short pieces this is usually accepted. Otherwise one replays some earlier steps before the piece, only to warm up the memory, without a loss. A transformer that sees the last 100 observations has no such problem. The price is more computing. Ni et al. (2022) found that recurrent model-free methods, set up with care, often match specialized methods for partially observed tasks.

Action masks follow the same principle. Whatever influenced the probabilities during acting, the observation, the mask, the memory and the normalization statistics, must be stored or must be reproducible. Layers that behave differently in training, such as dropout, break this rule too.

### Several agents

If several agents act together, the simplest approach treats each one as a PPO agent of its own and all others as a part of the world. This is called *independent PPO*. The world then changes while the others learn, so old values are wrong. A better baseline helps. During *training* one often knows more than an agent will know later. A critic may see the full state of all agents, while each actor sees only its own observation. This is *centralized training with decentralized execution*. It is allowed because the critic is not needed when acting. The combination with PPO is called MAPPO. Yu et al. (2022) report that it was competitive with off-policy methods in four cooperative benchmarks, with little tuning.

The clip has to be stricter here than for one agent. If each of ten agents changes the probability of its action by the factor 1.2, the probability of the joint action changes by $1.2^{10}=6.2$. In games between opponents, a further problem appears. A policy that beats the present opponent can lose against an older one. Therefore one trains against a collection of past policies.

### Distributed PPO and V-trace

**Synchronous.** Many workers act with the *same* version of the policy. When all have finished, the learner updates, sends the new weights, and the next round begins. The stored log-probabilities fit exactly. But everybody waits for the slowest worker. OpenAI Five (Berner et al., 2019), which won against the world champions of the game Dota 2, was trained in a distributed system for ten months on batches of about two million frames every two seconds.

**On one GPU.** If the simulation itself runs on the GPU, thousands of robots move at the same time and no data have to be copied. Rudin et al. (2021) taught a four-legged robot to walk on flat ground in less than four minutes in this way. The pieces are then very short, for example 24 steps, and the critic must close the gap.

**Asynchronous.** The workers do not wait. They act with the weights they have. The learner gets data of a policy $\mu$ that is a few versions older than the present policy $\pi$. Now the values estimated from these data belong to $\mu$. *V-trace* (IMPALA, Espeholt et al., 2018) corrects this with cut importance ratios. Let $\rho_t=\min(\bar\rho,\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)})$ and $c_t=\min(\bar c,\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)})$. The target for the value is

```math
v_t=V(s_t)+\sum_{k\ge t}\gamma^{k-t}\Big(\prod_{i=t}^{k-1}c_i\Big)\rho_k\big(r_{k+1}+\gamma V(s_{k+1})-V(s_k)\big).
```

It is a sum of TD errors as in GAE. Each error is weighted with $\rho_k$, because the action that produced it may be unusual for $\pi$. The product of the $c_i$ asks how likely it is that $\pi$ would have come to this place at all. As with GAE, we calculate it backwards. Let $x_t=v_t-V(s_t)$. Then the sum says $x_t=\rho_t\delta_t+\gamma c_tx_{t+1}$. If $\pi=\mu$, all ratios are 1 and $v_t$ is the return with the critic at the end. The actor uses $\rho_t\big(r_{t+1}+\gamma v_{t+1}-V(s_t)\big)$ as its advantage.

The two limits do different jobs. $\bar c$ limits the products and thereby the noise. It influences how fast the values are learned, not what they become. $\bar\rho$ changes the result. If all TD errors have the mean zero under the weights $\mu\min(\bar\rho,\pi/\mu)=\min(\bar\rho\mu,\pi)$, then $V$ is the value of the policy proportional to $\min(\bar\rho\mu,\pi)$, a compromise between the old and the new one.

```python
# V-trace targets, computed backwards, and the values they lead to.
import numpy as np

def vtrace(rewards, values, next_values, ratios, ended, terminal, gamma,
           rho_bar=1.0, c_bar=1.0, lam=1.0):
    """All arrays (time, streams). Returns value targets and policy advantages."""
    rho, c = np.minimum(rho_bar, ratios), lam * np.minimum(c_bar, ratios)
    after = gamma * next_values * (1 - terminal)
    delta = rho * (rewards + after - values)
    extra, targets = np.zeros(rewards.shape[1]), np.zeros_like(values)
    for t in reversed(range(len(rewards))):
        extra = delta[t] + gamma * c[t] * (1 - ended[t]) * extra
        targets[t] = values[t] + extra
    # The target of the next step, or the critic where the piece ends.
    follow = np.vstack([targets[1:], next_values[-1:]])
    follow = np.where(ended > 0, next_values, follow)
    adv = rho * (rewards + gamma * (1 - terminal) * follow - values)
    return targets, adv

# Learn values of an almost careful robot from robots that act at random.
target = np.array([[0.9, 0.1], [0.1, 0.9], [1.0, 0.0]])
exact = solve(target)[0][:2]
for bar in (1.0, 2.0):
    rng = np.random.default_rng(0)
    V, s = np.zeros(3), np.zeros(256, int)
    for k in range(3000):
        rows = []
        for t in range(8):
            a = rng.integers(2, size=256)
            luck = rng.random(256) < 0.5
            s2 = np.where(a == 0, np.where(luck, s, s + 1), F)
            r = np.where((s == L) & ~luck, -1.0, 7.0) * (a == 0)
            end = (s2 == END) * 1.0
            rows.append((s, r, s2, target[s, a] / 0.5, end))
            s = np.where(s2 == END, rng.integers(2, size=256), s2)
        S, Rw, S2, rho, end = map(np.array, zip(*rows))
        goal, _ = vtrace(Rw, V[S], V[S2], rho, end, end, GAMMA, bar, 1.0)
        step = 0.2 / (1 + k / 200)
        for state in (F, L):
            V[state] += step * (goal - V[S])[S == state].mean()
    cut = np.minimum(bar * 0.5, target)
    between = cut / cut.sum(1, keepdims=True)
    print("ratio limit %.0f: learned %s, value of the policy between %s, target %s"
          % (bar, np.round(V[:2], 2), np.round(solve(between)[0][:2], 2),
             np.round(exact, 2)))
```

| $\bar\rho$ | learned $(V_F,V_L)$ | value of the policy in between | value of the target policy |
|---:|---|---|---|
| 1 | (20.36, 15.07) | (20.36, 15.08) | (22.11, 16.90) |
| 2 | (22.11, 16.89) | (22.11, 16.90) | (22.11, 16.90) |

The data come from a robot that throws a coin. The target policy chooses the better action with probability 0.9 in each state. Its largest ratio is $0.9/0.5=1.8$. So the limit 2 never acts, and the values are right. The limit 1 cuts, and we learn the values of the policy in between, exactly as calculated.

PPO is sometimes used with slightly old data without any correction. The ratio must then use $\mu$, the policy that really acted, as "old". The stored log-probability guarantees this. The advantages remain those of the old policy.

## PPO for language models

### Tokens as actions

A language model that writes an answer is a policy. The state is the prompt $x$ together with the tokens written so far, the action is the next token, and the world only appends it. The reward often comes once, at the end, from a reward model, from a test program, or from the comparison with a known result. In addition one usually pays for every deviation from a fixed **reference model**, in order to keep the language and the abilities it had. Do not confuse the reference with the *old* policy. The old policy wrote the present batch and changes at every iteration. The reference stays the same.

There are two ways to look at the same problem. In the *view per answer*, the whole answer $y$ is one action, as with the streets. Its log-probability is the sum over the tokens, $\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid x,y_{< t})$. The gradient is $R(y)-b(x)$ times the sum of the scores. Every token of a good answer is praised, also the useless ones. In the *view per token*, a critic judges after each token how good the prospects are, and GAE gives each token its own advantage. With $\gamma=1$ and $\lambda=0$ this is the change of the prospects, $V(s_{t+1})-V(s_t)$.

Both have the same mean gradient if the critic is exact. The next program compares their noise in a toy language. An answer has 12 tokens, each is "good" or "bad", and the answer is right if at least 8 are good.

```python
# One reward per answer: a weight per answer or a weight per token?
import numpy as np
T, NEED = 12, 8            # 12 tokens; right if at least 8 are "good"

def tables(p):
    """V[t, c]: chance of a right answer after t tokens, c of them good."""
    V = np.zeros((T + 1, T + 2))
    V[T, NEED:] = 1.0
    for t in reversed(range(T)):
        V[t, :T + 1] = p * V[t + 1, 1:] + (1 - p) * V[t + 1, :T + 1]
    return V

def weights(good, V, reward, lam):
    """GAE over tokens with discount 1; the reward arrives with the last token."""
    n = len(good)
    c = np.hstack([np.zeros((n, 1), int), good.cumsum(1)])
    seen = V[np.arange(T + 1), c]
    seen[:, T] = 0.0                           # after the last token nothing follows
    delta = seen[:, 1:] - seen[:, :-1]
    delta[:, -1] += reward
    adv, later = np.zeros((n, T)), 0.0
    for t in reversed(range(T)):
        later = delta[:, t] + lam * later
        adv[:, t] = later
    return adv

rng = np.random.default_rng(0)
p = 0.5
V = tables(p)
h = 1e-5
logit = lambda z: tables(1 / (1 + np.exp(-z)))[0, 0]
print("chance of a right answer %.4f, exact gradient %.4f"
      % (V[0, 0], (logit(h) - logit(-h)) / (2 * h)))
good = (rng.random((400_000, T)) < p).astype(int)
reward = (good.sum(1) >= NEED) * 1.0
score = good - p
poor = np.full_like(V, 0.5)
rows = {"raw reward": np.repeat(reward[:, None], T, 1),
        "reward - mean of the prompt": np.repeat(reward[:, None] - V[0, 0], T, 1),
        "critic, lambda 1": weights(good, V, reward, 1.0),
        "critic, lambda 0": weights(good, V, reward, 0.0),
        "useless critic, lambda 1": weights(good, poor, reward, 1.0),
        "useless critic, lambda 0": weights(good, poor, reward, 0.0)}
for name, w in rows.items():
    g = (w * score).sum(1)
    print("%-28s mean %.4f  variance %.4f" % (name, g.mean(), g.var()))

# Many small ratios make a wild product.
for length in (100, 1000, 10_000):
    log_r = rng.normal(-0.5 * 0.02 ** 2, 0.02, size=(2000, length)).sum(1)
    print("%6d tokens, each ratio within about 2%%: middle 90%% of the "
          "answers' ratios %.2f to %.2f" % (length, *np.exp(
              np.quantile(log_r, [0.05, 0.95]))))
```

| weight of the token scores | mean gradient | variance |
|---|---:|---:|
| exact | 0.483 | |
| reward, 0 or 1 | 0.483 | 1.071 |
| reward minus the mean of the prompt | 0.483 | 0.678 |
| exact critic, $\lambda=1$ | 0.483 | 0.352 |
| exact critic, $\lambda=0$ | 0.484 | 0.091 |
| critic that always says 0.5, $\lambda=1$ | 0.484 | 0.516 |
| critic that always says 0.5, $\lambda=0$ | 0.040 | 0.061 |

An exact critic with $\lambda=0$ lowers the variance to a seventh of that with the prompt mean. This is what critics promise. The last row is the danger. A useless critic with $\lambda=0$ destroys the gradient. It has nearly zero mean, and its small variance looks good on the dashboard. The useless critic with $\lambda=1$ is just a constant baseline, and here it is even better than the mean reward. The best constant weights the rewards with the squared scores, and right answers have unusual, large scores.

How good are real critics on unfinished answers? Kazemnejad et al. (2024) found that in reasoning tasks they were barely better than chance when comparing alternative steps. This is why many systems work without one.

**One ratio per token or one per answer?** PPO usually clips each token's ratio. The ratio of the whole answer is the product. The last part of the program shows what a product does. If the ratios of the single tokens scatter by about 2 percent, the ratio of an answer with 1,000 tokens lies between 0.3 and 2.3 in the middle 90 percent of the cases, and with 10,000 tokens between 0.01 and 4. So one cannot clip the plain product with $\epsilon=0.2$. GSPO (Zheng et al., 2025) uses one ratio per answer, but takes the geometric mean over its tokens. Chapter 152 derives the difference.

The complete system, with reward model, reference, critic, masks and the bookkeeping of tokens, is described in Chapter 35, including one update by hand. Memory is the main difficulty: four large networks, and the generation of the answers takes most of the time. Chapter 91 treats the machinery.

### GRPO and other methods without a critic

If a critic is expensive and poor, take the baseline from the samples. Write several answers to the same prompt and compare each with the others. With rewards $1,1,0,0$ the mean is $\frac12$, and the advantages are $+\frac12,+\frac12,-\frac12,-\frac12$. This is the street example with a measured baseline. It removes the difficulty of the prompt: if all four are right, nobody is praised.

The mean contains the answer itself, so it is not completely independent of the action. For $G$ independent answers this shrinks the mean gradient by the factor $\frac{G-1}G$ and changes nothing else. The mean of the *other* answers is exactly unbiased. This variant is called RLOO (Ahmadian et al., 2024). They argue that for language models with a good start, REINFORCE with a good baseline is enough, and report better results than with PPO. **GRPO** (Shao et al., 2024) divides in addition by the spread within the group and uses PPO's clip per token. The division gives prompts that are almost always or almost never solved a larger weight. *Dr. GRPO* (Liu et al., 2025) removes the bias that favours long answers. *DAPO* (Yu et al., 2025) uses a wider upper limit for the clip, so that rare tokens can grow. *CISPO* (MiniMax, 2025) cuts the weight but keeps the gradient: the loss is $-\min(r,\text{limit})\hat A\log\pi$ with the weight held fixed, so no token is silenced. REINFORCE++ (Hu et al., 2025) normalizes the advantages over the whole batch and not within a group. Chapter 36 explains these methods with examples.

Everything in this chapter applies to them: the baseline, the ratio test before the first step, the masks (tool outputs and padding are not actions), the entropy, and the question of how far one batch can be trusted.

## Theory in depth: the policy-gradient theorem, convergence and improvement bounds

This part collects the results that research interviews ask for. We prove the theorem in the form with state distributions, connect critics with the natural gradient, ask whether gradient ascent finds the best policy and how fast, and derive the inequality behind trust regions. Each result is tested on a small decision process in which everything can be calculated exactly. The programs use their own random numbers, and their names begin with `t29_`.

### The policy-gradient theorem in occupancy form

For the robot we did not add over trajectories. We used "how often is each state visited" times "what happens at one visit". This is the more useful form of the theorem. Let the start state be drawn from a distribution $\mu$, and let $J(\theta)=\sum_s\mu(s)V^{\pi_\theta}(s)$. Recall the **occupancy** of Chapter 27, $d^\pi_\mu(s)=(1-\gamma)\sum_t\gamma^t\Pr(s_t=s)$. It is the share of discounted time that the policy spends in $s$.

**Theorem (Sutton et al., 2000).** For a differentiable policy in a finite decision process,

```math
\nabla_\theta J(\theta)=\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d^\pi_\mu}\thinspace\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}\big[\nabla_\theta\log\pi_\theta(a\mid s)\thinspace Q^\pi(s,a)\big].
```

*Proof.* Start from $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ and use the product rule. In $Q^\pi(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')$ only $V^\pi$ depends on $\theta$. So

```math
\nabla V^\pi(s)=\underbrace{\sum_a\nabla\pi(a\mid s)\thinspace Q^\pi(s,a)}_{g(s)}+\gamma\sum_a\pi(a\mid s)\sum_{s'}P(s'\mid s,a)\nabla V^\pi(s').
```

Look at the shape of this equation. It is a Bellman equation. The unknown is $\nabla V^\pi$, and $g(s)$ plays the role of the reward. The first part is what changes because we act differently *now*. The second is what changes because we will act differently *later*. We know the solution of a Bellman equation: the sum of all later "rewards", $\nabla V^\pi(s)=\sum_t\gamma^t\thinspace\mathbb E[g(s_t)\mid s_0=s]$. Take the mean over the start state and collect the visits to each state. The weight of $s$ becomes $\sum_t\gamma^t\Pr(s_t=s)=d^\pi_\mu(s)/(1-\gamma)$. Finally, $\nabla\pi=\pi\nabla\log\pi$ turns $g(s)$ into a mean over actions. $\square$

The surprising part is what does *not* appear. If we change the policy, the visits change too. Yet there is no derivative of $d^\pi$ in the formula. The proof shows why: the effect of later states is already contained in $Q$ and in the sum over time.

Since the mean score is zero, we may replace $Q^\pi$ by $A^\pi$. For a **table policy** with a separate logit $\theta_{s,a}$ for each pair, the score is $\mathbf 1[a=b]-\pi(b\mid s)$, and the theorem becomes

```math
\frac{\partial J}{\partial\theta_{s,a}}=\frac1{1-\gamma}\thinspace d^\pi_\mu(s)\thinspace\pi(a\mid s)\thinspace A^\pi(s,a).
```

Remember the factor $\pi(a\mid s)$. An action that is almost never taken gets almost no gradient, no matter how good it is. This is the cause of the slow learning that we saw and will analyse below.

### Compatible function approximation and the natural gradient

In practice $Q^\pi$ is replaced by a learned function $f_w$. When is the gradient still exact? Not only for a perfect critic. A special kind of critic is enough.

**Theorem (compatible features; Sutton et al., 2000; Konda and Tsitsiklis, 2000).** Let the critic be linear in the score, $f_w(s,a)=w^\top\nabla_\theta\log\pi_\theta(a\mid s)$, and let $w$ minimize the mean squared error $\mathbb E_{d^\pi_\mu,\pi}[(Q^\pi-f_w)^2]$. Then replacing $Q^\pi$ by $f_w$ leaves the policy gradient unchanged.

*Proof.* At the minimum the derivative with respect to $w$ is zero: $\mathbb E[(Q^\pi-f_w)\nabla\log\pi]=0$. This says $\mathbb E[Q^\pi\nabla\log\pi]=\mathbb E[f_w\nabla\log\pi]$. $\square$

The critic may be wrong, as long as its error has no component in the directions of the score. The gradient only looks at the critic through the score, so it cannot see the rest.

What is this $w$? Write the condition as $Fw=\mathbb E[Q^\pi\nabla\log\pi]$ with the Fisher matrix $F=\mathbb E_{d^\pi_\mu,\pi}[\nabla\log\pi\nabla\log\pi^\top]$. The right side is $(1-\gamma)\nabla J$. So $w=(1-\gamma)F^{-1}\nabla J$. *The weights of the compatible critic are the natural gradient*, up to a constant (Kakade, 2002). One can therefore calculate a natural-gradient step by a regression: explain the advantages by the scores, then step along the weights.

For a table policy this becomes very simple. What does adding $\eta w$ to the logits do? The scores of one state can represent any function of the action with mean zero, and the advantage is such a function. So the regression is perfect, and $w_{s,a}=A^\pi(s,a)$, up to a constant per state that a softmax does not feel. The natural step is $\theta\leftarrow\theta+\eta A^\pi/(1-\gamma)$. Written for the probabilities:

```math
\pi_{t+1}(a\mid s)\propto\pi_t(a\mid s)\exp\big(\eta A^{\pi_t}(s,a)/(1-\gamma)\big).
```

This is the formula of the KL penalty with $\beta=(1-\gamma)/\eta$. In optimization the method is called **mirror descent**. The factor $\pi(a\mid s)$ in the *gradient* has disappeared: every logit moves by its advantage, however rare the action is. In Chapter 152 the two directions appear as $g_a=A_a$ and $g_a=\pi_a(A_a-\mathbb E_\pi A)$. These are the natural and the ordinary gradient of one state.

The program checks the statements on a random process with 5 states and 3 actions. The formula with the occupancy agrees with finite differences to $3.2\times10^{-9}$. So does the gradient with the compatible critic. And the regression weights, centred in each state, equal the advantages to $2.1\times10^{-15}$.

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

$J$ is not a concave function of the parameters, not even for a table (Agarwal et al., 2021, give an example). So gradient ascent could stop on a small hill. For tables it does not. The key is an inequality that bounds the distance to the best value by the size of the gradient. We state it for the simplest description, where the parameters are the probabilities themselves:

```math
V^{\pi^\ast}(\rho)-V^\pi(\rho)\le\Big\Vert\frac{d^{\pi^\ast}_\rho}{d^\pi_\mu}\Big\Vert_\infty\max_{\bar\pi}\thinspace(\bar\pi-\pi)^\top\nabla_\pi V^\pi(\mu).
```

Here $\mu$ is the start distribution used for learning and $\rho$ the one used for judging. The fraction is the largest ratio of the two occupancies in any state.

*Proof.* The performance-difference lemma says that the left side is $`\frac1{1-\gamma}\sum_sd^{\pi^\ast}_\rho(s)\sum_a\pi^\ast(a\mid s)A^\pi(s,a)`$. A mean over actions is at most the maximum, so we may write $m(s)=\max_aA^\pi(s,a)$ instead of the inner sum. This maximum is never negative, because the mean of $A^\pi$ under $\pi$ is zero. So we may replace the weights $`d^{\pi^\ast}_\rho(s)`$ by the larger $C\thinspace d^\pi_\mu(s)$, where $C$ is the largest ratio. What is $\frac1{1-\gamma}\sum_sd^\pi_\mu(s)m(s)$? The derivative of $V^\pi(\mu)$ with respect to the probability $\pi(a\mid s)$ is $d^\pi_\mu(s)Q^\pi(s,a)/(1-\gamma)$. The policy $\bar\pi$ that takes the best action everywhere therefore gives $(\bar\pi-\pi)^\top\nabla_\pi V^\pi(\mu)=\frac1{1-\gamma}\sum_sd^\pi_\mu(s)m(s)$, and no other $\bar\pi$ gives more. $\square$

In words: if no allowed direction improves the value, the policy is optimal everywhere. The condition is that $C$ is finite. This holds if the learning starts in every state with positive probability, since $d^\pi_\mu\ge(1-\gamma)\mu$. So exploration is a hidden assumption. A state that is never visited gives no gradient.

There are no false hills. But there are very flat plains. Let us calculate how slow it is.

**The speed for two streets.** Let $\Delta$ be the difference of the two rewards and $\varepsilon=1-p$ the probability of the wrong street. Gradient ascent changes the logit at the speed $\Delta p(1-p)$, and $p$ changes $p(1-p)$ times as fast as the logit. So $\varepsilon$ falls at the speed $\Delta p^2\varepsilon^2$, and near the end, with $p\approx1$, $\dot\varepsilon=-\Delta\varepsilon^2$. The solution is $\varepsilon=1/(\Delta t+c)$. The error falls like $1/t$, not exponentially. For the natural gradient the logit grows at the constant speed $\Delta$, so $\varepsilon\approx e^{-\Delta t}$.

This holds in general. With exact gradients, softmax policy gradient converges at the rate $O(1/t)$ (Mei et al., 2020). The constant contains the smallest probability that the best action ever has, and it can be terrible. Li et al. (2021) construct processes with three actions on which the method needs $\frac1\eta\vert\mathcal S\vert^{2^{\Omega(1/(1-\gamma))}}$ steps, even from a harmless start. For a fixed number of states this grows doubly exponentially in the effective horizon.

**The speed of the natural gradient.** Agarwal et al. (2021) prove for rewards between 0 and 1, a uniform first policy and the multiplicative update

```math
V^\ast(\rho)-V^{\pi_T}(\rho)\le\frac{\log\vert\mathcal A\vert}{\eta T}+\frac1{(1-\gamma)^2T}.
```

No number of states and no ratio $C$ appears. The proof is short and worth knowing. Let $Z_t(s)$ be the factor that normalizes the update, so $\frac\eta{1-\gamma}A^{\pi_t}(s,a)=\log\frac{\pi_{t+1}(a\mid s)}{\pi_t(a\mid s)}+\log Z_t(s)$. Put this into the performance-difference lemma for $\pi^\ast$ against $\pi_t$. The mean over $\pi^\ast$ of $\log\frac{\pi_{t+1}}{\pi_t}$ is the difference of two divergences:

```math
V^\ast(\rho)-V^{\pi_t}(\rho)=\frac1\eta\thinspace\mathbb E_{s\sim d^{\pi^\ast}_\rho}\big[D_{\mathrm{KL}}(\pi^\ast\Vert\pi_t)-D_{\mathrm{KL}}(\pi^\ast\Vert\pi_{t+1})+\log Z_t(s)\big].
```

Add these equations for $t=0,\ldots,T-1$. The divergences cancel except the first, which is at most $\log\vert\mathcal A\vert$ for a uniform first policy, and the last, which we may drop. It remains to bound the sum of the $\log Z_t$. The same lemma for $\pi_{t+1}$ against $\pi_t$ says that the improvement of one step is $\frac1\eta$ times the mean of $D_{\mathrm{KL}}(\pi_{t+1}\Vert\pi_t)+\log Z_t\ge\log Z_t$ over the new visits. Each $\log Z_t$ is nonnegative, because $\log\mathbb E[e^X]\ge\mathbb E[X]=0$. If we start in the distribution $`d^{\pi^\ast}_\rho`$, the new visits have at least $(1-\gamma)$ times this weight. Hence $\frac1\eta\mathbb E[\log Z_t]$ is at most $\frac1{1-\gamma}$ times the improvement of step $t$. These improvements add up to at most the largest possible value, $\frac1{1-\gamma}$. Divide the sum by $T$ and use that the values never fall. $\square$

**With entropy regularization**, the objective gets a unique, not quite certain, best policy, and the plains disappear. The convergence becomes exponentially fast, for the ordinary gradient (Mei et al., 2020) and for the natural one (Cen et al., 2021). Chen et al. (2026) extend this result for the ordinary gradient flow beyond tables, to policies that are linear in given features, under assumptions on the critic. The price is that the limit is the best policy of the *regularized* problem. Methods of the mirror-descent type converge exponentially without regularization if the step sizes grow (Xiao, 2022), and with regularizers (Lan, 2022).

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

The program runs exact versions on a random process with 5 states, 3 actions and $\gamma=0.9$. It counts the steps until the value is within 0.001 of the best.

| start | method | steps needed | gap after 100 | after 1,000 | after 10,000 | after 20,000 |
|---|---|---:|---:|---:|---:|---:|
| uniform | gradient, step 1 | 3,355 | 0.038 | 0.0034 | | |
| uniform | with entropy, $\tau=0.01$ | 4,947 | 0.044 | 0.0044 | | |
| uniform | natural, $\eta=0.1$ | 65 | | | | |
| bad | gradient, step 1 | more than 20,000 | 2.70 | 2.68 | 2.68 | 1.65 |
| bad | with entropy, $\tau=0.01$ | more than 20,000 | 2.71 | 2.68 | 1.65 | 1.38 |
| bad | natural, $\eta=0.1$ | 150 | 0.024 | | | |

In the bad start every best action has the probability of about 0.1 percent. The ordinary gradient then stands still for ten thousand steps. This looks exactly like a local optimum. It is a plain.

**With samples the picture changes.** Is the natural gradient always better, then? No. The last program had exact advantages. With samples, the natural direction for the chosen action is its advantage *divided by its probability*. A lucky or merely positive reward for a rare action causes a giant step.

```python
# Two streets (5 and 3 euros): the speed of the gradient, exact and with samples.
import numpy as np

def exact_paths(natural, step=0.1, times=(10, 100, 1000, 10_000)):
    theta, out = 0.0, []
    for t in range(1, max(times) + 1):
        p = 1 / (1 + np.exp(-theta))
        theta += step * (2.0 if natural else 2.0 * p * (1 - p))
        if t in times:
            # Missing euros, 2 (1 - p).
            out.append(2 * np.exp(-np.logaddexp(0, theta)))
    return out

def sampled(natural, step=0.1, trips=10_000, runs=4000, seed=0):
    """Unbiased estimates of the same two directions from one trip each."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(runs)
    for t in range(trips):
        p = 1 / (1 + np.exp(-np.clip(theta, -500, 500)))
        left = rng.random(runs) < p
        if natural:                                      # 5 / p  or  -3 / (1 - p)
            change = np.where(left, 5 / np.maximum(p, 1e-12),
                              -3 / np.maximum(1 - p, 1e-12))
        else:
            change = np.where(left, 5 * (1 - p), -3 * p)
        theta = theta + step * change
    p = 1 / (1 + np.exp(-np.clip(theta, -500, 500)))
    return 2 * (1 - p).mean(), (p < 0.01).mean()

for name, natural in (("ordinary", False), ("natural", True)):
    print("%-8s exact: missing after 10, 100, 1000, 10000 steps:" % name,
          " ".join("%.1e" % x for x in exact_paths(natural)))
    gap, stuck = sampled(natural)
    print("%-8s one trip per step: missing %.3f, stuck on the wrong street %.1f%%"
          % (name, gap, 100 * stuck))
```

| two streets, step 0.1 | missing euros after 10 steps | 100 | 1,000 | 10,000 | with one trip per step, after 10,000 trips |
|---|---:|---:|---:|---:|---|
| ordinary | 0.76 | 0.13 | 0.010 | 0.0010 | 0.001 missing, 0% stuck |
| natural | 0.24 | $4\cdot10^{-9}$ | almost 0 | almost 0 | 0.58 missing, 29% stuck |

The exact columns show $1/t$ against an exponential. In the last column the natural gradient, estimated without bias but without a baseline, is certain of the *wrong* street in 29 percent of the runs. Mei et al. (2021) prove that this is unavoidable in a sense. Without outside information, a method that uses only its own samples either converges to the best policy with certainty, but then not faster than $O(1/t)$, or it is faster and fails with positive probability. Good baselines, small steps, large batches and entropy make the failure less likely. This is a theoretical reason for the brakes in TRPO and PPO.

### The improvement bound behind TRPO

How much can the surrogate be wrong? Let $\pi$ be the old and $\pi'$ the new policy. Write $\bar A(s)=\mathbb E_{a\sim\pi'(\cdot\mid s)}A^\pi(s,a)$ for the mean advantage of the new choice in $s$, $\varepsilon=\max_s\vert\bar A(s)\vert$, and $\mathrm{TV}(s)=\frac12\Vert\pi'(\cdot\mid s)-\pi(\cdot\mid s)\Vert_1$, the *total variation*. It is the probability mass that has to be moved to turn one choice into the other. For $(0.5,0.5)$ and $(0.7,0.3)$ it is 0.2.

**Lemma (shift of the visits).** $`\Vert d^{\pi'}_\mu-d^\pi_\mu\Vert_1\le\frac{2\gamma}{1-\gamma}\mathbb E_{s\sim d^\pi_\mu}[\mathrm{TV}(s)]`$.

*Proof.* As row vectors, $d=(1-\gamma)\mu^\top G$ with $G=(I-\gamma P_\pi)^{-1}$, and $d'$ in the same way with $G'$. For two inverses, $G'-G=G\big(G^{-1}-G'^{-1}\big)G'=\gamma G(P_{\pi'}-P_\pi)G'$. So $d'-d=\gamma\thinspace d\thinspace(P_{\pi'}-P_\pi)G'$. Read this from left to right. In state $s$ the two policies move differently. A difference $\mathrm{TV}(s)$ in the actions causes a difference of at most $2\mathrm{TV}(s)$ in the next state, measured as the sum of absolute values. The mean over $d$ is at most $2\mathbb E_d[\mathrm{TV}]$. Then $G'$ follows this difference through all later times. It is a sum of the matrices $\gamma^tP_{\pi'}^t$, each of which cannot enlarge the sum of absolute values except by its factor $\gamma^t$. Together this is $1/(1-\gamma)$. $\square$

**Theorem (Achiam et al., 2017).**

```math
J(\pi')-J(\pi)\ge\frac1{1-\gamma}\thinspace\mathbb E_{s\sim d^\pi_\mu}\big[\bar A(s)\big]-\frac{2\gamma\varepsilon}{(1-\gamma)^2}\thinspace\mathbb E_{s\sim d^\pi_\mu}\big[\mathrm{TV}(s)\big].
```

*Proof.* The performance-difference lemma gives $J(\pi')-J(\pi)=\frac1{1-\gamma}\sum_sd'(s)\bar A(s)$. Write $d'=d+(d'-d)$. The first part is the surrogate. The second is at least $-\Vert d'-d\Vert_1\varepsilon$, and the lemma bounds the shift. $\square$

The first term is what TRPO and PPO maximize. It is linear in the change of the policy. The penalty is a product of two quantities, $\varepsilon$ and TV, that both grow with the change. So it is *quadratic* for small changes, and a small enough step in a good direction always wins. This is the whole idea of a trust region in one sentence. By Pinsker's inequality (Chapter 3) $\mathrm{TV}\le\sqrt{D_{\mathrm{KL}}/2}$, and by Jensen's inequality the same holds for the means. So a limit on the *mean* KL divergence limits the penalty.

**Conservative policy iteration.** The oldest method of this kind (Kakade and Langford, 2002) mixes: with probability $\alpha$ act like a better policy $\pi''$, else like the old one. Then $\bar A(s)=\alpha X(s)$ with $X(s)=\mathbb E_{\pi''}A^\pi(s,\cdot)$, and $\mathrm{TV}\le\alpha$. With $\bar X=\mathbb E_{d}[X]$ and $m=\max_s\vert X(s)\vert$ the guaranteed improvement is $\frac{\alpha\bar X}{1-\gamma}-\frac{2\gamma m\alpha^2}{(1-\gamma)^2}$. This parabola has its top at $\alpha=\frac{(1-\gamma)\bar X}{4\gamma m}$, with the height $\frac{\bar X^2}{8\gamma m}$.

*By hand.* The coin-tossing robot wants to become the careful one. The advantages of the careful choices are 2.583 at full and 2 at low battery. The occupancies are $0.2\cdot\frac{10}3=0.667$ and $0.2\cdot\frac56=0.167$. So $\bar X=2.06$ and $m=2.58$. The best certified mixture is $\alpha=0.2\cdot2.06/(4\cdot0.8\cdot2.58)=0.05$, and the certified gain is 0.26 euros. Yet we know that the full step, $\alpha=1$, brings 12 euros. The theorem is right and far too careful. Its penalty contains $(1-\gamma)^{-2}$, which is 10,000 for $\gamma=0.99$. This is why TRPO does not use the bound itself. It keeps its shape, a surrogate and a limit on the divergence, and chooses the size of the limit by experience. With this the guarantee is gone.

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

The program draws 2,000 pairs of policies on a random process with 8 states, 3 actions and $\gamma=0.9$, from tiny to complete changes. Neither the theorem nor the lemma is violated. If less than 1 percent is mixed in, the surrogate predicts the true change with a median relative error of 0.0005. If more than 30 percent is mixed in, the error is 0.098. The bound is then negative for *all* pairs, while the true change is negative for only 54 percent of them. For large steps the certificate says nothing.

### Two-timescale actor-critic and action-dependent baselines

**Two time scales.** The experiment with the robot suggested that the critic must be faster. Konda and Tsitsiklis (2000) proved convergence of an actor-critic with a linear, compatible critic if the step sizes $\alpha_t$ of the actor and $\beta_t$ of the critic satisfy $\alpha_t/\beta_t\to0$. (The general theorem about two speeds is due to Borkar, 1997.) The idea of the proof is simple. Seen from the fast critic, the actor stands still, so the critic converges to the values of the present policy. Seen from the slow actor, the critic has always finished. So the actor follows the gradient with a correct critic, up to an error that vanishes. In practice the ratio is not driven to zero. One gives the critic a larger learning rate or more steps. Su et al. (2026) analyse PPO with learned critic, clip and reused batches as one coupled system and give conditions of this kind for finite numbers of samples.

**Baselines that see the action.** Could a baseline $b(s,a)$ that knows the action remove even more noise? It is not free. Its contribution to the mean is $\sum_a\pi(a\mid s)\nabla\log\pi(a\mid s)b(s,a)=\nabla_\theta\sum_a\pi_\theta(a\mid s)b(s,a)$, with $b$ held fixed. This is the gradient of the mean of $b$, which is not zero. We must add it back. For a softmax the sum can be calculated. For a Gaussian policy and a simple $b$ it can be calculated too, or estimated by differentiating through $a=\mu+\sigma\xi$. Q-Prop (Gu et al., 2017) is of this kind.

*By hand.* At the streets take $b=(5,3)$, the exact rewards. Then the noisy part $(R-b)$ times the score is always zero, and the added term $\nabla\sum_a\pi(a)b(a)=2p(1-p)$ is the exact gradient. So with a perfect $b$ the noise of the *present action* disappears completely. But we have already seen that in long tasks the noise of the *later* steps dominates, and it remains. Tucker et al. (2018) took the variance apart in this way. They found that learned action-dependent baselines did not reduce it on common benchmarks compared with a good state baseline. The gains reported before came from details of the programs in which these deviated from the described methods.

### Entropy, soft Q-learning and policy gradients

Chapter 28 learns values and acts greedily, this chapter learns a policy. With entropy in the objective, the two families meet. Suppose every step pays $r-\tau\log\pi(a\mid s)$. For given action values the best policy in one state is $\pi(a)=e^{Q(a)/\tau}/\sum_be^{Q(b)/\tau}$, and its value is the *soft maximum* $V=\tau\log\sum_be^{Q(b)/\tau}$ (Chapters 28 and 30). Solve the first formula for $Q$:

```math
Q(s,a)=V(s)+\tau\log\pi(a\mid s).
```

So a table of $Q$ values *is* a value function plus a policy, written in other coordinates. The advantage is $\tau\log\pi$.

Now make a gradient step of Q-learning towards a target $y$, that is, on $\frac12(Q-y)^2$ with actions drawn from $\pi$. The derivative is $(Q-y)\nabla Q=(V+\tau\log\pi-y)\thinspace(\nabla V+\tau\nabla\log\pi)$. Call $\tilde r=y-\tau\log\pi$ the target with the entropy bonus. The first bracket is $-(\tilde r-V)$, minus the advantage of the entropy-regularized problem. Multiply out:

```math
(Q-y)\nabla Q=-\tau\thinspace(\tilde r-V)\nabla\log\pi+(V-\tilde r)\nabla V.
```

The first term is a policy-gradient step, scaled by $\tau$, with the baseline $V$. The second is the gradient of $\frac12(V-\tilde r)^2$, a critic that learns the value. So one step of soft Q-learning is one step of an actor-critic. Schulman, Chen and Abbeel (2017) worked this out, also for longer returns.

```python
# Soft Q-learning and the entropy-regularised actor-critic take the same step.
import torch
torch.manual_seed(1)
D = torch.float64
tau = 0.5
base = torch.randn(1, dtype=D, requires_grad=True)          # the state value
prefs = torch.randn(4, dtype=D, requires_grad=True)         # one number per action
target = torch.randn(4, dtype=D)                            # targets for Q(s, a)

def parts():
    log_pi = prefs.log_softmax(0)
    return base, log_pi, base + tau * log_pi                # V, log pi, Q

V, log_pi, Q = parts()
pi = log_pi.exp().detach()
assert torch.allclose(tau * torch.logsumexp(Q / tau, 0), V)  # V is the soft maximum
q_loss = (pi * 0.5 * (Q - target) ** 2).sum()
q_grad = torch.autograd.grad(q_loss, (base, prefs))

V, log_pi, Q = parts()
reward = target - tau * log_pi.detach()                     # entropy bonus included
adv = reward - V.detach()
actor = -(pi * adv * log_pi).sum()                          # policy gradient
critic = 0.5 * (V - (pi * reward).sum()) ** 2
pg_grad = torch.autograd.grad(tau * actor + critic, (base, prefs))
for a, b in zip(q_grad, pg_grad):
    print(a.numpy().round(6), b.numpy().round(6))
    assert torch.allclose(a, b)
```

Both lines of the output show the same numbers from both programs. The equality has conditions: the regularized problem, the same data, actions from the present policy, and a critic weight that fits. Without entropy ($\tau\to0$) the policy would be the maximum, and the correspondence is lost.

### What is known about PPO

PPO is used far more than it is understood. Here is the state of knowledge.

*It is no trust region.* Wang et al. (2019) showed that the clip neither bounds the ratio nor the divergence. They proposed a version that pulls samples back when the divergence is too large. Colletti and Holzinger (2026) show that the gradient of the clipped objective is exactly that of a KL penalty whose weight is different for each sample and jumps at the border. *It does not do what the theory describes.* Ilyas et al. (2020) measured deep policy-gradient programs. The surrogate did not match the true landscape of the rewards, the learned values did not fit the true ones, and the estimated gradients agreed poorly with the "true" gradient. *There are proofs for simplified versions.* Huang et al. (2023) prove global convergence for a variant of PPO with a clip, with a rate of $O(1/\sqrt T)$ for the best iterate with neural networks. In their result the clip range influences only the constant. Dai et al. (2026) treat sampled gradients for tables with a regularized objective. *Other objectives exist.* Simple Policy Optimization (Xie et al., 2024) replaces the clip by a loss that keeps the ratios inside the region more strictly. "Mirror learning" (Kuba et al., 2022) describes a whole class of updates, including TRPO and PPO, for which guarantees can be given.

A good summary for an interview: PPO is an approximate mirror-descent step on the sampled states. The version with the KL penalty is such a step. The clip is a cheap and imperfect substitute for the penalty.

The next program shows the first point, with a policy whose parameters are shared. There are 200 situations, five actions, and one batch of 512 samples that is used for 20 epochs, with $\epsilon=0.2$.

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

| | after epoch 1 | 4 | 10 | 20 |
|---|---:|---:|---:|---:|
| with clip: ratios outside $[0.8,1.2]$ | 0.260 | 0.469 | 0.557 | 0.605 |
| with clip: largest ratio | 1.68 | 2.05 | 2.37 | 2.58 |
| with clip: KL estimate | 0.015 | 0.034 | 0.051 | 0.066 |
| without: ratios outside | 0.385 | 0.820 | 0.908 | 0.938 |
| without: largest ratio | 1.97 | 4.20 | 4.87 | 4.98 |
| without: KL estimate | 0.028 | 0.306 | 0.869 | 1.507 |

With the clip, more than half of the samples end outside the range, because other samples keep moving the shared parameters. Without the clip the divergence is 23 times larger. The clip slows the drift a great deal. It is not a wall.

## Judging results and choosing a method

### How to compare two runs

Policy gradients are random in four places: the initial weights, the actions, the environment and the order of the mini-batches. Our table has a version whose agents score between 9 and 500 steps with the same settings. If you show the best of these, you can prove anything.

Use at least ten seeds for small tasks and say how many. Report the spread. With many tasks, combine them with the *interquartile mean*, the mean of the middle half of all runs, and give an interval by resampling the runs, as Agarwal et al. (2021) recommend. Tune all methods with the same effort, on other seeds than those of the comparison. Compare at equal numbers of environment steps *and* at equal computing time, because the order can change: Hamed et al. (2026) report that PPO reached a usable policy faster on the clock than SAC and TD-MPC2, although it needed more samples. Report the policy as it will be used, with or without randomness. Henderson et al. (2018) and Patterson et al. (2023) discuss these questions in depth.

**Practice.** Method A reaches the scores 10, 12, 14, 16, 18 with five seeds, method B 13, 15, 17, 19, 21. Is B better?

**Solution.** The means are 14 and 17. The variance of each group (divisor 4) is 10, so the standard error of a mean is $\sqrt{10/5}=1.41$, and that of the difference is 2. The difference of 3 is 1.5 standard errors. The $t$ value 1.5 with 8 degrees of freedom has a two-sided p-value of about 0.17. B may be better, but these data do not show it. If both were run on the same five random environments, compare the pairs. Here every pair would differ by 3, but only if the runs were really paired.

### When to choose another method

PPO is a good first choice if data are cheap, for example from a fast simulator, if the actions are discrete and very many, as with tokens, or if stability matters more than the number of samples. It needs little tuning and works with images, memory and mixed actions.

Choose something else in the following cases. *Each step is expensive*, as on a real robot: use a method that reuses old data, such as SAC, or a learned model of the world (Chapter 30). Sabatini et al. (2026) report that with changes to the initialization, the handling of time limits and longer returns, SAC can match PPO also in massively parallel simulation. *There are only recorded data*: use offline methods, since a policy gradient needs its own fresh data. *The simulator can be differentiated*: gradients through the simulation can have much less noise, but they fail at contacts and over long times. Zhang (2026) argues that the smoothing by noise and the coverage of the start states matter more than which of the two estimates one takes. *There is only one decision without later consequences*: this is a bandit (Chapter 31). *Good examples exist and the reward is hard to define*: start with cloning. *The rewards are extremely rare*: first solve the exploration, by demonstrations, by an easier sequence of tasks, or by special bonuses. And if the task can be solved by planning in a known small model, do not learn at all.

## Recent work, 2024 to December 2026

What follows is taken from the abstracts. We repeated none of the experiments, and many works of 2026 are not yet reviewed.

**Generative policies.** A Gaussian has one peak. If one can pass an obstacle on the left or on the right, its mean leads into the obstacle. Diffusion and flow models can represent both ways. The difficulty is that their probability is hard to calculate, and PPO needs a ratio. DPPO (Ren et al., 2024) treats each denoising step as an action with a Gaussian probability and refines robot policies in this way. FPO (McAllister et al., 2025) replaces the ratio by a comparison of the flow-matching losses and trains such policies from the beginning. The authors report an advantage over Gaussian policies especially if the agent gets little information about its goal.

**Parallel simulation and the trainability of networks.** Besides the works on batches and staggered starts mentioned above, Moalla et al. (2024) propose an additional loss that keeps the features of PPO stable. Ellis et al. (2024) observe that Adam reacts badly when the size of the gradients jumps after each new batch, and reset its time counter. Tan et al. (2024) regard the total change of one PPO iteration as an *update direction*, to which a second optimizer with its own step size and momentum can be applied, and report improvements on two of three benchmark families.

**Trust regions for language models.** The fixed clip per token was designed for a handful of actions. Qi et al. (2026) argue that a ratio is a poor measure when the vocabulary is large. It restricts rare tokens too much and frequent ones too little, and they limit a direct estimate of the divergence instead. BandPO (Li et al., 2026) calculates a clip range that depends on the probability of the token. Mao et al. (2026) note that early tokens influence all later ones, so they should be limited more strictly, and they add up the changes along the text. EPIC (Li et al., 2026) weights with the ratio of the whole beginning of the text. ACPO (Huang et al., 2026) cuts the product of ratio and advantage.

**The return of the critic.** Critics were dropped because they were poor. Several works of 2026 ask whether they were only trained badly. Shan et al. (2026) train the critic with a cross-entropy, like a language model, and hold it near its older version, and report large gains in sample efficiency on tasks with search tools. Qi et al. (2026, "Best Practice Critic Optimization") combine bounded predictions, Monte Carlo targets and unnormalized advantages with a critic that may see the correct answer during training. They report results equal to or better than those of a group baseline with a single answer per prompt. Notice how much of this chapter returns there: the biased critic, the scale of the values, the normalization, and extra information for the critic.

**Theory of post-training.** Huang, Jiang, Kakade and Malladi (2026) show that REINFORCE can drive the probability of the best answers almost to zero while the mean reward rises, and that this can happen with exact gradients. It is our plain from the bad start. They show that resetting the reference of a KL penalty to the most recent policy, which is a mirror-descent step, mitigates it. Li (2026) divides the fall of the entropy during training into two parts: the policy becomes more certain in the same situation, or it moves to situations in which it is more certain. In the reported experiments the second part dominated at the beginning. An entropy bonus acts only on the first.

**Sample complexity.** Cesani et al. (2026) show that policy gradients that reuse old samples in a variance-reduced form need on the order of $\epsilon^{-2}$ samples for an error $\epsilon$, up to logarithms, under a condition like the gradient inequality above, and that no method does better in this order.

## Implementation laboratory

The first program contains the pieces in their smallest form: the score-function gradient with and without a baseline, the density of a squashed Gaussian, the behaviour of the clip, and a complete PPO agent that learns to balance a pole. In the first part look at the variances. All three rewards, 10, 11 and 12, are positive and similar, and the baseline lowers the variance of the estimate from 75 to 0.25. In the second part a density must integrate to 1. In `rollout_advantages`, the two flags are used as in the main text. The small test with the result `[[2.6, 4.24], [10., 2.]]` covers a truncation, an ordinary step and a true end. If you write your own function, begin with such a test. The training at the end uses one seed. Its curve goes up and down, which is normal, and says nothing about the quality of the settings.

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

A two-coordinate action has log-probabilities $(-0.2,-0.3)$ under the policy that collected it and $(-0.1,-0.25)$ under the new policy. If the coordinates are independent given the state, the joint log-probabilities are −0.5 and −0.35. The ratio is $e^{0.15}=1.16$, one number for the whole action. A program that forgets the sum over the coordinates produces two ratios and clips them separately, which is a different objective. The next program also checks where gradients flow: into the parameters of the new policy, and not into the stored action, the old log-probability or the critic.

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

**"Derive the policy gradient."** The objective is the mean return, a sum over trajectories of probability times return. Only the probability depends on the parameters, and $\nabla p=p\nabla\log p$, so $\nabla J=\mathbb E[R\nabla\log p_\theta(\tau)]$. The logarithm of the trajectory probability is a sum. The parts of the environment do not contain $\theta$ and disappear. What remains is $\sum_t\nabla\log\pi_\theta(a_t\mid s_t)$. Rewards from before an action can be dropped, and a baseline can be subtracted. With $V$ as the baseline, the weight becomes the advantage.

**"Why does a baseline not bias the gradient?"** Because probabilities sum to one. The mean score in a state is $\sum_a\nabla\pi(a\mid s)=\nabla1=0$. A baseline that does not depend on the action multiplies this zero. If it depends on the action, the argument fails and a correction is needed.

**"What problem do TRPO and PPO solve?"** A step that is too large changes the policy, and the changed policy collects bad data, from which it cannot recover. Both methods keep the new policy near the one that collected the batch. TRPO limits the mean KL divergence, finds the direction with conjugate gradients and checks the step with a line search. PPO uses ordinary gradient steps and removes the gain from moving a probability ratio beyond $1\pm\epsilon$.

**"Does PPO guarantee the ratio stays in the clip range?"** No. A clipped sample stops pushing, but the parameters are shared, and other samples move it further. Even in theory, the clipped objective is indifferent to a larger change. So one watches the KL divergence and the clip fraction and stops the epochs if necessary.

**"Why must old log-probabilities be frozen and advantages fixed during PPO epochs?"** They describe the policy that collected the data, and the whole surrogate is built around it. If the old log-probabilities are recalculated, all ratios are 1, the clip never acts, and the program makes many unprotected steps on old data.

**"How do you handle bounded continuous actions?"** There are three ways. Cut the Gaussian sample before it goes to the motor, store the *uncut* sample and use its Gaussian density. Or squash it with a tanh and subtract the logarithm of the derivative. Or use a Beta distribution. The mistake to avoid is to put the cut action into the Gaussian density. In our test this made the gradient wrong by a quarter.

**"Explain the main advantages of PPO over vanilla policy gradients and over TRPO, and the role of clipping, entropy bonus, advantage normalization and GAE."** *(Reported: XPeng, PracHub, 2025, in our wording.)* A vanilla policy gradient uses each batch once. PPO reuses it several times, because the ratio corrects for the changed policy and the clip removes the reason to go too far. Compared with TRPO it needs no second derivatives and no line search and works with shared networks and mini-batches. Clipping limits the drift from the data, but does not guarantee anything. The entropy bonus delays the moment at which the policy becomes certain. Advantage normalization makes the learning rate independent of the reward scale. GAE trades the noise of long returns against the errors of the critic. A good answer adds that studies found the implementation details as important as the clip.

**"Where is PPO between on-policy and off-policy?"** *(Reported: XPeng, PracHub, 2025, in our wording.)* It is on-policy with a short memory. Each batch comes from the present policy, is used for a few epochs with ratios, and is thrown away. The ratios correct the actions, not the states and not the advantages, so the correction holds only near the old policy. An off-policy method such as SAC learns $Q$, which may come from any policy, and can use old data for a long time.

**"What is the difference between the critic's role in PPO and in SAC?"** In PPO the critic is $V$ and serves as a baseline and a shortcut for long returns. The actor learns from recorded actions. In SAC the critic is $Q$, and the actor climbs its slope with respect to the action. So an error of the critic hurts SAC directly, while PPO with $\lambda=1$ would still have a right mean gradient.

**"Your policy gradient has a huge variance. Name five things you can do."** Use the reward-to-go instead of the full return. Subtract a state baseline. Shorten the credit with GAE, if the critic is decent. Collect more episodes per update, from many environments in parallel. Scale rewards and normalize advantages, so that one batch does not dominate. Further options are a shorter horizon or an easier start, and better rewards.

## Hard interview questions with worked answers

Policy-gradient methods are asked about in interviews for reinforcement learning, for language models and for research engineering, because the training of language models after pretraining uses them (Chapters 35 and 36). The hard questions are about variance, about trust regions, and about the details that decide whether a program works.

**Q1 (math). "Why can you replace the full return by the reward-to-go in REINFORCE, and what does it buy?"** The basic estimator is $\nabla J=\mathbb{E}[\sum_t\nabla\log\pi(a_t\mid s_t)\thinspace G_0]$. Take a reward that was received before time $t$. Given the history up to $s_t$, it is a fixed number. The mean of the score over $a_t$ is $\sum_a\nabla\pi(a\mid s_t)=0$. So the product has the mean zero, and past rewards contribute only noise. Without them, each score is multiplied by the sum of the later rewards. The mean is the same, and the variance is usually lower. The same identity allows a baseline. In the program below, with ten steps and a policy of one parameter, all three estimators have the same mean. The variance is 93 with the full return, 35 with the reward-to-go, and 6.1 if we also subtract the expected reward-to-go.

**Q2 (math). "What is the variance-minimizing constant baseline?"** For one parameter let $g=\nabla\log\pi(a)$. The variance of $g(R-b)$ is $\mathbb E[g^2(R-b)^2]$ minus the square of the mean, and the mean does not depend on $b$. Setting the derivative to zero gives $b^\ast=\mathbb E[g^2R]/\mathbb E[g^2]$. It is the mean reward in which each action is weighted with its squared score. In the example of the program, a Gaussian policy with the reward $2+a^2$, the variance is 30.8 without a baseline, 9.9 with the mean reward 3, and 5.9 with $b^\ast=5$. For a vector there are two versions. One common number for all coordinates uses $\Vert g\Vert^2$. A separate one per coordinate uses the square of this coordinate. In practice one takes a learned $V(s)$. It is not optimal, but it adapts to the state. For language models one takes the mean reward of several answers to the same prompt, a sampled version of $V$.

**Q3 (math). "Derive the natural policy gradient and explain TRPO's constraint."** The ordinary gradient is the steepest direction if distances are measured in the parameters. This depends on how we describe the policy. Measure by the KL divergence instead. For small steps it is $\frac12\delta^\top F\delta$ with $F=\mathbb{E}[\nabla\log\pi\nabla\log\pi^\top]$, because the first-order term contains the mean score and vanishes. Maximizing $g^\top\delta$ with $\frac12\delta^\top F\delta\le\epsilon$ gives $g=\nu F\delta$, so $\delta=\sqrt{2\epsilon/(g^\top F^{-1}g)}\thinspace F^{-1}g$. This step does not depend on the choice of the parameters. TRPO calculates $F^{-1}g$ with conjugate gradients, which need only products $Fv$, and then shortens the step until the true mean divergence is small enough and the surrogate has improved. The justification is a bound: the true improvement is at least the surrogate minus a penalty for the change of the policy. The practical method uses a mean divergence, samples and approximations, so the guarantee does not carry over.

**Q4 (math). "Write PPO's clipped objective and say exactly when its gradient is zero."** With the ratio $r_t$ and the advantage $A_t$, PPO maximizes $\mathbb{E}[\min(r_tA_t,\thinspace\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)A_t)]$. For $A_t>0$ the function is $r_tA_t$ up to $r_t=1+\epsilon$ and constant beyond. For $A_t< 0$ it is $r_tA_t$ down to $r_t=1-\epsilon$ and constant below. So the gradient is zero exactly if the ratio has left the interval in the *favourable* direction, or if $A_t=0$. If it left in the unfavourable direction, the unclipped term is the smaller one, and its gradient brings the ratio back. The gradient of the sample being zero does not mean that its ratio stands still.

**Q5 (depth). "List the PPO implementation details that matter most."** Say for each what it does. Correct ends of episodes, with bootstrapping at time limits: in our experiment one wrong flag ruined one of two tasks. GAE with $\lambda$ near 0.95. Normalized observations and scaled rewards, so that the networks see numbers of size 1. Advantages normalized per mini-batch. Several epochs with shuffled mini-batches. A small initialization of the last policy layer. Adam with a falling learning rate, and a limit of about 0.5 for the gradient length. An entropy bonus for discrete actions. A limit on the KL divergence. Value clipping is common but doubtful. Engstrom et al. (2020) attribute most of PPO's gain over TRPO to such details. Then add the honest remark: which of them matters depends on the task. For language models further points are the KL penalty to the reference, the reward per token or per answer, and padding.

**Q6 (math). "For a Gaussian policy, give the score function, and explain why the variance of policy-gradient estimates blows up as the policy becomes deterministic."** The scores are $(a-\mu)/\sigma^2$ for the mean and $(a-\mu)^2/\sigma^2-1$ for $\log\sigma$. The deviation $a-\mu$ has the size $\sigma$, so the score for the mean has the size $1/\sigma$. If the reward near $\mu$ is about $c$, the estimate has a variance of about $c^2/\sigma^2$. Its mean stays finite and tends to the slope of the reward, by Stein's lemma. So we try to measure a slope by comparing points that lie closer and closer together. A good baseline removes the constant $c$. The remaining noise of the reward is still divided by $\sigma$. Remedies are a lower limit for $\sigma$, an entropy bonus, or the other kind of estimate, $a=\mu+\sigma\xi$ with the slope of a learned $Q$, as in SAC (Chapter 30).

**Q7 (depth). "Why is PPO called on-policy if it reuses data for several epochs, and what limits the reuse?"** The batch is collected with the present policy. From the second mini-batch on, the policy has changed and the data are a little old. The ratio corrects the choice of actions. It does not correct which states were visited, and the advantages still belong to the old policy. These errors are small near the old policy and grow with the distance. So 3 to 10 epochs are typical. In our experiment 30 epochs worked as well as 10, with an adjusted learning rate, while one epoch was much worse. A method that is meant for old data learns $Q$ and does not need the ratio.

**Q8 (debugging). "In your PPO run the policy entropy drops to near zero within a few iterations and returns stop improving. What happened, and what do you change?"** The policy became nearly certain before it had seen anything better. First find out why. A large KL divergence and clip fraction mean that the steps are too large: lower the learning rate or the number of epochs, or stop early. Normal steps in a constant direction point to the advantages: unnormalized large rewards, or one lucky episode. Check the initialization of the last layer and the entropy weight in relation to the reward scale. For Gaussian policies look at $\sigma$ in each coordinate. In language models the same thing appears as answers that all look alike. Remedies there are a wider upper clip, a KL penalty to the reference, and harder prompts (Chapter 36).

**Q9 (depth). "Actor-critic methods introduce bias through the critic. When does this hurt, and how is it controlled?"** The value of the *present* state is only a baseline and does no harm. The value of the *next* state depends on the action, so its error enters the gradient. It hurts if the critic ranks the next states wrongly: early in training, after a jump of the policy, with rare rewards, or if the state lacks information. Then the gradient may point the wrong way, and more data do not help. The parameter $\lambda$ controls how much we rely on the critic. At $\lambda=1$ only the value at the cut remains. Further means are a faster critic, separate networks and normalized targets. In theory there is one more: a critic that is linear in the scores and fitted by least squares causes no bias at all.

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

**Q10 (math). "State and prove the policy-gradient theorem in its state-occupancy form."** Differentiate $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ by the product rule and insert $Q^\pi=R+\gamma PV^\pi$. The result is $\nabla V^\pi(s)=g(s)+\gamma\sum_{s'}P_\pi(s,s')\nabla V^\pi(s')$ with $g(s)=\sum_a\nabla\pi(a\mid s)Q^\pi(s,a)$. This is a Bellman equation with $g$ as the reward, so $\nabla V^\pi$ is the discounted sum of the later $g$. Collect the visits: $\nabla J=\frac1{1-\gamma}\mathbb E_{d^\pi_\mu}\mathbb E_\pi[\nabla\log\pi\thinspace Q^\pi]$. Three remarks earn points. The dynamics are never differentiated, and neither is the distribution of the states. The states carry the discounted weights, and the usual programs, which weight all states equally, do not follow the gradient of $J$. For a table with softmax the gradient is $d(s)\pi(a\mid s)A(s,a)/(1-\gamma)$, so rare good actions get almost nothing.

**Q11 (math). "What is compatible function approximation, and how does it connect to the natural gradient?"** Let the critic be $f_w=w^\top\nabla\log\pi$, fitted by least squares under the visits and actions of the policy. At the minimum, the error is orthogonal to the scores, and this is exactly the statement that the gradient with $f_w$ equals the gradient with $Q$. The solution is $w=F^{-1}\mathbb E[\nabla\log\pi\thinspace Q]=(1-\gamma)F^{-1}\nabla J$, the natural gradient. So one can explain the advantages by the scores and step along the weights. For a table this means $\pi\leftarrow\pi\exp(\eta A/(1-\gamma))$, normalized. In our program with exact values the natural gradient needs 65 steps where the ordinary one needs 3,355. From a bad start it needs 150, while the other stands still.

**Q12 (math). "Can policy gradient get stuck in a bad local optimum?"** For tables with exact gradients and a start distribution that covers all states, no. The performance-difference lemma gives an inequality: the distance to the optimum is at most the mismatch of the visits times the best improvement that the gradient promises. If nothing is promised, the policy is optimal. But the landscape has flat plains. The error falls like $1/t$, and the constant contains the smallest probability of a best action. Li et al. (2021) give examples in which the number of steps is doubly exponential in the effective horizon. In practice there are three further reasons to get stuck: a network that cannot represent the best policy, samples that never contain the good action, and steps so large that the policy becomes certain too early.

**Q13 (math). "Derive the bound that justifies trust regions, and say why TRPO does not use it directly."** The performance-difference lemma gives $J(\pi')-J(\pi)=\frac1{1-\gamma}\mathbb E_{d^{\pi'}}[\bar A]$, where $\bar A(s)$ is the mean old advantage of the new choice. We only have the old visits. Replacing $d^{\pi'}$ by $d^\pi$ costs at most $\Vert d^{\pi'}-d^\pi\Vert_1\max\vert\bar A\vert$. The visits shift by at most $\frac{2\gamma}{1-\gamma}\mathbb E_{d^\pi}[\mathrm{TV}]$, since a different action changes the next state and the change lasts for the discounted rest. So the improvement is at least the surrogate minus $\frac{2\gamma\varepsilon}{(1-\gamma)^2}\mathbb E_{d^\pi}[\mathrm{TV}]$. The penalty is quadratic in the change, so small steps in a good direction are safe. But its factor is enormous for a long horizon. In our robot example the bound certifies a step of 5 percent and a gain of 0.26, while the full step brings 12. TRPO therefore keeps a limit on the divergence and chooses its size by experience.

**Q14 (math). "Your colleague drops the factor $`\gamma^t`$ in front of the score. Is the result still a gradient?"** In general not. Take two decisions with separate logits, where the second is reached only after the first succeeds. The true gradient is $(\gamma p'q,\gamma pq')$. Without the factor it is $(\gamma p'q,pq')$. For the gradient of a smooth function both mixed derivatives would be equal. Here they are $\gamma p'q'$ and $p'q'$. The usual update is a heuristic that gives late states the same weight as early ones. This is often what we want, because a policy should be good at all times. But a statement such as "PPO maximizes the discounted return" is not correct.

**Q15 (coding). "Before the first optimizer step, the PPO ratio is not 1 for some samples. What are the causes?"** *(Reported in a similar form for a GRPO loop: Anthropic, PracHub, 2026, in our wording.)* The ratio compares two calculations of the same probability with the same weights, so the calculations differ. Check the inputs: the same observation statistics, the same action mask, the same memory state with resets. Check the action: the uncut sample, the same latent $u$ for a squashed action, the sum over all coordinates. Check the network: dropout off, the same temperature, the same precision. Check the bookkeeping: shifted indices, wrong order of time and environments, padding. If the acting is done by a separate inference engine, small differences from another arithmetic are normal, and larger ones show different weights. Our program shows what each of these errors does to the ratios. After the first step, ratios different from 1 are what we expect.

**Q16 (design). "Design and train a PPO pipeline for a control task. What do you specify?"** *(Reported: XPeng, PracHub, 2025, in our wording.)* Begin with the task: what counts as success, what ends an episode, which limits must never be broken. Then the interface: observations with units and running statistics, actions with their ranges and the way they are bounded, the control rate. Choose $\gamma$ so that the effective horizon covers the consequences of an action. Rewards: few terms, each justified, with a test whether a cheating policy could get them. Data: as many parallel simulations as the hardware allows, started at different phases, pieces of 32 to 256 steps, both end flags. Learning: separate networks, GAE with 0.95, clip 0.2, about 5 to 10 epochs, a falling learning rate, a stop at a divergence of about 0.02. Log the return, the lengths, the divergence, the clip fraction, the entropy, the explained variance. Test first on a one-step version. Evaluate with fixed seeds, without exploration noise if it will be used like that, and under changed masses, friction and delays. Save the network together with the statistics of the inputs. For a real robot vary the simulation during training and begin with low speeds.

**Q17 (depth). "Why do many language-model systems use no critic, and when would you want one?"** One answer has one reward at the end, and several answers to the same prompt can be written cheaply in parallel. Their mean is a good baseline and costs no training. A critic as large as the policy doubles the memory, and real critics judged half-finished answers poorly. A critic becomes attractive if the episodes are long and contain many steps, such as calls of tools. Then writing eight complete episodes per task is expensive, and one wants to know *which* step was good. In our toy language an exact critic lowered the variance by a factor of 7 compared with the prompt mean, and a useless one with $\lambda=0$ destroyed the gradient. So the question is how good the critic can be made. Several works of 2026 report progress.

**Q18 (math). "Maximize the mean advantage minus a KL penalty in one state. What is the solution, and where do you meet it again?"** Maximize $\sum_a\pi(a)A(a)-\beta\sum_a\pi(a)\log\frac{\pi(a)}{\pi_{\text{old}}(a)}$ with probabilities that sum to one. The derivatives must all be equal, so $\log\frac{\pi(a)}{\pi_{\text{old}}(a)}=A(a)/\beta+\text{const}$ and $\pi\propto\pi_{\text{old}}e^{A/\beta}$. It appears as the natural-gradient step of a table policy, as the target policy of SAC with a uniform old policy, as the weights of advantage-weighted regression, and as the optimal answer distribution in RLHF, where the old policy is the reference. The penalty in the other direction, as in PPO's penalty version, also has a unique solution but no such simple formula.

**Q19 (depth). "In your experiments PPO without advantage normalization is better. Do you remove it?"** Not on this evidence alone. Ask how the learning rate was chosen for both, how many seeds there are, and how large the difference is compared with its standard error. In our own table the version without it was better by 1.4 standard errors on one task and clearly worse on the other. Normalization is a protection against an unknown reward scale. If the scale is known and fixed, it can be left out, and then small advantages remain small, which is right near the optimum. I would keep it as the default, test on more tasks, and look at batches with very small advantage spread.

**Q20 (depth). "Why does a policy become certain of a wrong action, although every update is unbiased?"** Unbiased means right on average over many repetitions of the *same* step. A learning run is a single path. A lucky reward makes an action more likely, so it is sampled more often, so it is reinforced more often. Without a baseline every positive reward does this. At the same time the alternative is seen less and less, and its gradient carries its small probability as a factor. In our program with the natural gradient and one sample per step, 29 percent of the runs ended on the wrong street. Baselines, smaller steps, larger batches, entropy and limits on the change of the policy make it less likely.

## Exercises

**Exercise 29.1.** For a softmax policy over three actions with probabilities $(0.5,0.3,0.2)$, the sampled action is 2 with advantage $+2$. What is the policy-gradient update direction on the logits?

*Solution.* The advantage times (one-hot vector minus probabilities): $2\thinspace((0,1,0)-(0.5,0.3,0.2))=(-1,1.4,-0.4)$. The components sum to zero, because adding the same number to all logits changes nothing.

**Exercise 29.2.** Show that the optimal constant baseline minimizing the variance of a single-sample REINFORCE estimator is $b^\ast=\mathbb{E}[\Vert g\Vert^2R]/\mathbb{E}[\Vert g\Vert^2]$, where $g=\nabla\log\pi$.

*Solution.* The variance, summed over the components, is $\mathbb{E}[\Vert g\Vert^2(R-b)^2]-\Vert\mathbb{E}[gR]\Vert^2$. The second part does not contain $b$, because the mean of $g(R-b)$ is the same for every $b$. The derivative of the first part is $-2\mathbb{E}[\Vert g\Vert^2(R-b)]$. Setting it to zero and solving for $b$ gives the formula. It is a minimum, since the parabola opens upwards.

**Exercise 29.3.** With $\epsilon=0.2$ and a negative advantage, the ratio of a sample has reached 1.5 during an update epoch. What is the gradient of the clipped objective with respect to the ratio?

*Solution.* The two candidates are $1.5\hat A$ and $1.2\hat A$. For a negative $\hat A$ the first is smaller, so the minimum is $r\hat A$ and the gradient is $\hat A< 0$. It pushes the ratio down. Clipping removes only gradients that would move the ratio further in the favourable direction.

**Exercise 29.4.** Show that $`\mathbb{E}_{a\sim\pi_{\text{old}}}[(r-1)-\log r]=D_{\mathrm{KL}}(\pi_{\text{old}}\Vert\pi_\theta)`$ with $r=\pi_\theta/\pi_{\text{old}}$, and that each term is nonnegative.

*Solution.* If the new policy uses no action that was impossible before, $\mathbb{E}[r]=\sum_a\pi_\theta(a)=1$, so $\mathbb{E}[r-1]=0$. And $\mathbb{E}[-\log r]=\sum_a\pi_{\text{old}}(a)\log\frac{\pi_{\text{old}}(a)}{\pi_\theta(a)}$ is the divergence. The function $x-1-\log x$ has the derivative $1-1/x$. It falls until $x=1$ and rises afterwards, and at 1 it is 0. So it is never negative.

**Exercise 29.5.** Why might an RLHF PPO run show reward rising while the KL to the reference grows rapidly, and what would you do?

*Solution.* The policy probably exploits mistakes of the reward model. It moves to answers unlike those on which the reward model was trained, and there its scores mean little. Read samples first. Then increase the weight of the KL penalty or control it with a target, lower the learning rate, and judge the policy with people or with a reward model that was not used in training. Go back to the last good version (Chapter 36).

**Exercise 29.6.** For a tabular softmax policy, show that $\partial J/\partial\theta_{s,a}=d^\pi_\mu(s)\pi(a\mid s)A^\pi(s,a)/(1-\gamma)$.

*Solution.* Only the choices in state $s$ depend on $\theta_{s,a}$, and $\partial\log\pi(b\mid s)/\partial\theta_{s,a}=\mathbf 1[a=b]-\pi(a\mid s)$. The mean over $b$ of this times $Q(s,b)$ is $\pi(a\mid s)Q(s,a)-\pi(a\mid s)\sum_b\pi(b\mid s)Q(s,b)=\pi(a\mid s)(Q(s,a)-V(s))$. The theorem supplies the weight $d^\pi_\mu(s)/(1-\gamma)$.

**Exercise 29.7.** Show that the NPG update for a tabular softmax policy, $\theta\leftarrow\theta+\eta A^\pi/(1-\gamma)$, is the solution of $\max_{\pi'}\sum_a\pi'(a\mid s)A^\pi(s,a)-\frac{1-\gamma}\eta D_{\mathrm{KL}}(\pi'(\cdot\mid s)\Vert\pi(\cdot\mid s))$ in each state.

*Solution.* With $\beta=(1-\gamma)/\eta$ the maximizer is $\pi'\propto\pi e^{A/\beta}=\pi e^{\eta A/(1-\gamma)}$, as derived in the section on the penalty. The logits of the right side are $\theta+\eta A/(1-\gamma)$, up to a constant per state, and this is the update.

**Exercise 29.8.** Prove $\Vert x^\top(I-\gamma P)^{-1}\Vert_1\le\Vert x\Vert_1/(1-\gamma)$ for a stochastic matrix $P$.

*Solution.* The inverse is $\sum_t\gamma^tP^t$. Its entries are nonnegative, and each row of $P^t$ sums to 1, so each row of the inverse sums to $\sum_t\gamma^t=1/(1-\gamma)$. Hence $`\Vert x^\top(I-\gamma P)^{-1}\Vert_1\le\sum_i\vert x_i\vert\sum_j[(I-\gamma P)^{-1}]_{ij}=\Vert x\Vert_1/(1-\gamma)`$.

**Exercise 29.9.** In the PPO laboratory, why can the ratio of a clipped sample keep growing although its own gradient is zero?

*Solution.* All samples share the parameters. The gradients of the others change $\theta$, and with it the probability of the clipped sample's action. The momentum of the optimizer also continues earlier movements. Clipping removes only this sample's own incentive. Nothing in the objective pulls the ratio back, unless a KL penalty or a rollback term is added.

### More practice, from easy to hard

**Exercise 29.10.** A robot goes left with probability 0.6. Left pays 10, right pays 5. Calculate the slope of the mean reward with respect to the logit, and the REINFORCE estimate after each kind of trip without a baseline.

*Solution.* The slope is $(10-5)\cdot0.6\cdot0.4=1.2$. Left gives $10\cdot0.4=4$, right gives $5\cdot(-0.6)=-3$. Check: $0.6\cdot4-0.4\cdot3=1.2$.

**Exercise 29.11.** Repeat it with the baseline 7, which is the best one here, and explain where 7 comes from.

*Solution.* Left gives $3\cdot0.4=1.2$, right gives $(-2)\cdot(-0.6)=1.2$. Both are exact. The best baseline exchanges the probabilities: $10\cdot0.4+5\cdot0.6=7$. The mean reward would be 8.

**Exercise 29.12.** All rewards of a task are between −3 and −1. What does REINFORCE without a baseline do after a very good action with the reward −1? Is it wrong?

*Solution.* It makes this action less likely, since the weight is negative. It makes worse actions even less likely. On average over many samples the probabilities move in the right direction, because the probabilities must sum to one. A single step is misleading, and the noise is large. A baseline of −2 repairs it.

**Exercise 29.13.** An episode has the rewards $0,0,1$ and $\gamma=0.9$. Write the weights of the three scores in the correct gradient of the discounted return, and the weights in a usual program.

*Solution.* The reward-to-go values are 0.81, 0.9 and 1. With the factor $\gamma^t$ all three weights are 0.81: the reward is worth 0.81 at the start, and each of the three actions contributed to it. A usual program uses $0.81,0.9,1$.

**Exercise 29.14.** A critic predicts $V=(1,2)$ for the two states of an episode with the rewards $(0,4)$ that ends truly after the second step. Take $\gamma=1$ and calculate the advantages for $\lambda=0$, $\lambda=1$ and $\lambda=0.5$.

*Solution.* The TD errors are $0+2-1=1$ and $4+0-2=2$. For $\lambda=0$ the advantages are $(1,2)$. For $\lambda=1$ they are $(3,2)$, which is the return 4 minus the values. For $\lambda=0.5$ the first is $1+0.5\cdot2=2$, so $(2,2)$.

**Exercise 29.15.** The same episode, but it was cut by a time limit after the second step, and the critic says 3 for the last state. What changes?

*Solution.* The second TD error becomes $4+3-2=5$. For $\lambda=1$ the advantages are $(6,5)$. The program must not add anything from the next episode.

**Exercise 29.16.** A Gaussian policy has $\mu=1$ and $\sigma=0.5$. The action $a=2$ had the advantage −1. In which directions do $\mu$ and $\log\sigma$ move?

*Solution.* The scores are $(2-1)/0.25=4$ and $1/0.25-1=3$. Multiplied by −1, both go down. The mean moves away from the bad action, and the spread shrinks, because the bad action was far out.

**Exercise 29.17.** What is the entropy of the policy $(0.5,0.25,0.25)$, and by how much does an entropy bonus of $c_e=0.01$ change the loss?

*Solution.* $0.5\log2+2\cdot0.25\log4=0.5\cdot0.693+0.5\cdot1.386=1.040$. The loss contains $-0.01\cdot1.040=-0.0104$.

**Exercise 29.18.** With $\epsilon=0.1$ and the advantages $+3$ and −3, calculate the clipped objective and its derivative with respect to the ratio at $r=0.8$ and $r=1.2$.

*Solution.* $\hat A=3$: at 0.8 the objective is $\min(2.4,2.7)=2.4$ with derivative 3. At 1.2 it is $\min(3.6,3.3)=3.3$ with derivative 0. $\hat A=-3$: at 0.8 it is $\min(-2.4,-2.7)=-2.7$ with derivative 0. At 1.2 it is $\min(-3.6,-3.3)=-3.6$ with derivative −3.

**Exercise 29.19.** A token had the old log-probability −4.0 and has the new one −3.7. Calculate the ratio. Is it clipped at $\epsilon=0.2$ if the advantage is positive? By how much did the probability itself change?

*Solution.* $e^{0.3}=1.35$, so it is clipped. The probability went from 0.0183 to 0.0247, a change of 0.0064. For rare tokens the clip stops very small absolute changes.

**Exercise 29.20.** You have 8 environments, 128 steps each, mini-batches of 256 and 4 epochs. How many gradient steps does PPO make per iteration, and how many iterations are needed for one million environment steps?

*Solution.* The batch has $8\cdot128=1{,}024$ samples, so 4 mini-batches per epoch and 16 gradient steps. One million steps need about 977 iterations and 15,600 gradient steps.

**Exercise 29.21.** Show that the mean score of a Gaussian with respect to $\mu$ and to $\log\sigma$ is zero.

*Solution.* $\mathbb E[(a-\mu)/\sigma^2]=0$, since the mean of $a$ is $\mu$. $\mathbb E[(a-\mu)^2/\sigma^2-1]=\sigma^2/\sigma^2-1=0$, by the definition of the variance.

**Exercise 29.22.** Calculate the Fisher information of a Gaussian for $\mu$ with a known $\sigma$. What does the natural gradient do with the ordinary one?

*Solution.* $F=\mathbb E[(a-\mu)^2/\sigma^4]=1/\sigma^2$. The natural gradient is $\sigma^2$ times the ordinary one. If the reward has the same slope, the ordinary gradient takes the same step in $\mu$ for a narrow and for a wide policy, although the narrow policy changes far more. The natural step is measured in units of the spread.

**Exercise 29.23.** For two Gaussians with the same $\sigma$ and means $\mu$ and $\mu+\delta$, the KL divergence is $\delta^2/(2\sigma^2)$. Prove it, and compare with $\frac12F\delta^2$.

*Solution.* The mean of $\log\frac{\pi(a)}{\pi'(a)}=\frac{(a-\mu-\delta)^2-(a-\mu)^2}{2\sigma^2}=\frac{-2\delta(a-\mu)+\delta^2}{2\sigma^2}$ is $\frac{\delta^2}{2\sigma^2}$, because $a-\mu$ has the mean 0. With $F=1/\sigma^2$ both are equal. Here the quadratic approximation is exact.

**Exercise 29.24.** The gradient is $g=(3,1)$ and the Fisher matrix is diagonal with the entries 9 and 1. Give the directions of the ordinary and the natural gradient and the natural step for $\epsilon=0.01$.

*Solution.* The natural direction is $(3/9,1/1)=(0.333,1)$. The ordinary one points mostly along the first axis, the natural one along the second, where the policy is less sensitive. $g^\top F^{-1}g=1+1=2$. The factor is $\sqrt{0.02/2}=0.1$, so the step is $(0.0333,0.1)$. Check: $\frac12(9\cdot0.0333^2+0.1^2)=0.01$.

**Exercise 29.25.** A policy that gives four actions the logits $z$ is changed to $z+5$ in all logits. How does the policy change? What does this say about the Fisher matrix?

*Solution.* It does not change, because the common factor $e^5$ cancels. So the direction $(1,1,1,1)$ has zero divergence, and $F$ has the eigenvalue 0 for it. $F$ cannot be inverted. This is one reason for the damping in TRPO.

**Exercise 29.26.** In the mask example the estimate $(r-1)-\log r$ gave 0.19 instead of 0.69. Where is the missing 0.5?

*Solution.* It is the probability mass that the new policy puts on the action that the old policy could never take. $\mathbb E_{\text{old}}[r]$ is only $\frac12$ and not 1, so the added term $r-1$ has the mean $-\frac12$.

**Exercise 29.27.** A group of four answers has the rewards $(1,0,0,0)$. Calculate the advantages with the group mean, with the mean of the others, and with GRPO's division by the spread (divisor $G$).

*Solution.* The mean is 0.25: $(0.75,-0.25,-0.25,-0.25)$. The mean of the others is 0 for the first and $\frac13$ for the rest: $(1,-\frac13,-\frac13,-\frac13)$, which is $\frac43$ times as large. The spread is $\sqrt{0.25\cdot0.75}=0.433$, so GRPO gives $(1.73,-0.58,-0.58,-0.58)$.

**Exercise 29.28.** An old policy chose an action with probability 0.02. After an update it has the probability 0.05 in PPO with $\epsilon=0.2$. Is this a bug?

*Solution.* Not necessarily. The ratio is 2.5. The clip only removes the sample's own push beyond 0.024. Other samples can move the shared parameters. For rare actions this is common, and the KL divergence changes little. Watch it if many samples have such ratios.

**Exercise 29.29.** Eight agents each change the probability of their own action by a factor of at most 1.1. What is the largest factor for the joint action? Which clip range per agent would keep the joint factor below 1.2?

*Solution.* $1.1^8=2.14$. We need $(1+\epsilon)^8\le1.2$, so $\epsilon\le1.2^{1/8}-1=0.023$.

**Exercise 29.30.** Write the V-trace target for two steps with the ratios 2 and 0.5, $\bar\rho=\bar c=1$, $\gamma=1$, and the TD errors $\delta_0=1$, $\delta_1=4$. Compare it with the target without any correction.

*Solution.* The cut ratios are 1 and 0.5. $v_0-V(s_0)=1\cdot1+1\cdot0.5\cdot4=3$. Without a correction it would be $1+4=5$. The second action was half as likely under the present policy, so its surprise counts half.

**Exercise 29.31.** Show that adding the same function $c(s)$ to all action values of a state does not change the policy gradient, but that adding $c(s,a)$ does in general.

*Solution.* The first addition contributes $c(s)$ times the mean score, which is zero. The second contributes $\sum_a\nabla\pi(a\mid s)c(s,a)$, the gradient of the mean of $c$. For two actions with $c=(1,0)$ this is $p(1-p)\ne0$.

**Exercise 29.32.** Entropy regularization with $\tau$: two actions have the values 1 and 0. Find the best policy for $\tau=1$ and $\tau=0.1$, and the loss in mean reward compared with the certain choice.

*Solution.* $\pi_1=1/(1+e^{-1/\tau})$. For $\tau=1$ it is 0.731, a loss of 0.269. For $\tau=0.1$ it is 0.99995, a loss of about $5\cdot10^{-5}$.

**Exercise 29.33.** Policy gradient at the two streets with the difference $\Delta=2$ follows $\dot\varepsilon=-2\varepsilon^2$ near the end. How long does it take from $\varepsilon=0.01$ to 0.001, and from 0.001 to 0.0001? Compare with the natural gradient.

*Solution.* From $1/\varepsilon=2t+c$ the time is half the change of $1/\varepsilon$: $(1000-100)/2=450$ and then $4{,}500$. Each further digit costs ten times as much. The natural gradient has $\varepsilon\approx e^{-2t}$, so each digit costs $\ln(10)/2=1.15$.

**Exercise 29.34.** Prove that $L_{\text{old}}(\theta)$, the surrogate with the ratio, has at $\theta=\theta_{\text{old}}$ the same gradient as the mean of $\hat A\log\pi_\theta(a\mid s)$. Do they still agree after one step?

*Solution.* $\nabla\frac{\pi_\theta}{\pi_{\text{old}}}=\frac{\pi_\theta}{\pi_{\text{old}}}\nabla\log\pi_\theta$. At the old parameters the fraction is 1. After one step it is not, and the surrogate weights each sample with the present ratio, while the logarithm does not. The logarithm has a further problem: for a negative advantage it goes to $+\infty$ as the probability goes to zero, so bad actions are pushed away without a limit. The ratio is limited below by 0.

**Exercise 29.35.** With a mixture $\pi'=(1-\alpha)\pi+\alpha\pi''$, show $\mathrm{TV}(s)\le\alpha$ and $\bar A(s)=\alpha\thinspace\mathbb E_{\pi''}A^\pi(s,\cdot)$.

*Solution.* $\pi'-\pi=\alpha(\pi''-\pi)$, and half the sum of absolute values of a difference of two distributions is at most 1. For the second, $\sum_a\pi'(a)A(a)=(1-\alpha)\sum_a\pi(a)A(a)+\alpha\sum_a\pi''(a)A(a)$, and the first sum is zero.

**Exercise 29.36.** The bound for the mixture is $\frac{\alpha\bar X}{1-\gamma}-\frac{2\gamma m\alpha^2}{(1-\gamma)^2}$. Take $\gamma=0.99$, $\bar X=0.1$ and $m=1$. Find the best $\alpha$ and the guaranteed gain. How many such steps would you need for a gain of 1?

*Solution.* $\alpha=0.01\cdot0.1/(4\cdot0.99)=0.00025$. The gain is $0.01/(8\cdot0.99)=0.0013$. About 800 steps, if $\bar X$ and $m$ remained the same. This shows why nobody uses the bound to choose steps.

**Exercise 29.37.** A sample has $\hat A=1$ and $r=1.5$. Compare the gradient with respect to the parameters in PPO, without a clip, and in CISPO with the upper limit 1.2.

*Solution.* PPO: zero. Without a clip: $1.5\nabla\log\pi$. CISPO holds the weight $\min(1.5,1.2)$ fixed and differentiates the logarithm: $1.2\nabla\log\pi$. So the token still learns, but with a limited weight. The policy can therefore move further from the old one than with PPO.

**Exercise 29.38.** Your PPO run uses 4,096 robots, pieces of 24 steps, $\gamma=0.99$ and $\lambda=0.95$. How much of the weight of the TD errors lies beyond the end of the piece for the first step? And for a step in the middle? What follows for the critic?

*Solution.* The weights are $(\gamma\lambda)^l=0.9405^l$. The share beyond $n$ steps is $0.9405^n$. For $n=24$ this is 0.23, for $n=12$ it is 0.48. So for a typical step about half of the credit that GAE would like to use is replaced by the critic's value at the cut. The critic must be good, or the pieces must be longer.

### Check the hand calculations

The last program repeats the small calculations of the text and the exercises.

```python
# The small hand calculations of this chapter.
from math import e, exp, log, log1p, pi, sqrt, tanh
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

# Two streets: single estimates, means, variance, best baseline.
def two(p, rewards, b=0.0):
    x = np.array([(rewards[0] - b) * (1 - p), -(rewards[1] - b) * p])
    w = np.array([p, 1 - p])
    return x, w @ x, w @ x**2 - (w @ x) ** 2
assert near(two(0.8, (5, 3))[0], [1, -2.4]) and near(two(0.8, (5, 3))[1], 0.32)
assert near(two(0.8, (5, 3), 4.6)[0], [0.08, 1.28])
assert near([two(0.8, (5, 3))[2], two(0.8, (5, 3), 4.6)[2]], [1.8496, 0.2304])
assert near(two(0.8, (5, 3), 3.4)[0], [0.32, 0.32]) and near(0.544 / 0.16, 3.4)
assert near(two(0.6, (10, 5))[0], [4, -3]) and near(two(0.6, (10, 5), 7)[0], [1.2, 1.2])
# The robot that throws a coin.
v = np.linalg.solve([[0.4, -0.2], [-0.4, 0.8]], [3.5, 1.5])
n = np.linalg.solve([[1 - 0.6, -0.4], [-0.2, 1 - 0.2]], [1, 0])
q = [7 + 0.4 * v.sum(), 0.8 * v[0], 0.8 * v[0], 3 + 0.4 * v[1]]
assert near(v, [12.92, 8.33]) and near(q, [15.5, 10.33, 10.33, 6.33])
assert near(n, [10 / 3, 5 / 6]) and near([n[0] * 5.1667 / 4, n[1]], [4.31, 0.833])
assert near([0.833 / 4.306, 3.91 / 15.32], [0.1935, 0.2552]) and near(0.9**50, 0.00515)
# Entropies, scores, a squashed action.
def H(p):
    return -sum(x * log(x) for x in p)
assert near([H([0.5, 0.3, 0.2]), H([0.9, 0.1]), H([0.5, 0.25, 0.25])],
            [1.03, 0.325, 1.04])
gauss = log(0.2) + 0.5 * log(2 * pi * e)
assert near([1 / 0.25, 0.2 / 0.01, gauss], [4, 20, -0.19], 0.01)
assert near(exp(0.125), 1.133) and near(0.9 * (log(0.9) + H([0.9, 0.1])), 0.198)
assert near(0.198 / 0.09, log(9))
u = 0.7
assert near(log(1 - tanh(u) ** 2), 2 * (log(2) - u - log1p(exp(-2 * u))))
# GAE.
def gae(delta, gl):
    out, later = [], 0.0
    for x in reversed(delta):
        later = x + gl * later
        out.append(later)
    return out[::-1]
d = [1 + 0.45 - 0.4, 2 + 0.54 - 0.5, 3 + 0.63 - 0.6]
assert near(d, [1.05, 2.04, 3.03]) and near(gae(d, 0.9), [5.340, 4.767, 3.03])
assert near(gae(d, 0.45)[0], 2.582) and near(1 + 1.8 + 2.43 + 0.729 * 0.7 - 0.4, 5.34)
assert gae([1, 2], 0.5) == [2, 2] and gae([1, 2], 1) == [3, 2]
assert gae([1, 5], 1) == [6, 5]
# KL divergences and natural steps.
def kl2(p, q):
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))
sig = lambda t: 1 / (1 + exp(-t))
assert near(kl2(0.5, sig(-3)), 0.855) and near([0.5 * log(0.5 / 0.047)], [1.18])
step = sqrt(0.02 / 2) * np.array([1 / 3, 1])
assert near(step, [0.0333, 0.1]) and near(0.5 * (9 * step[0] ** 2 + step[1] ** 2), 0.01)
# One PPO update by hand.
q1 = sig(0.3)
slope = 0.5 * (q1 / 0.5 * 2 * (1 - q1) + (1 - q1) / 0.5 * 2 * q1)
q2 = sig(0.3 + 0.3 * slope)
assert near([q1, q1 / 0.5, (1 - q1) / 0.5, slope], [0.574, 1.149, 0.851, 0.978])
assert near([q2, q2 / 0.5, (1 - q2) / 0.5], [0.644, 1.288, 0.712])
# KL estimate with a missing action, Gaussian shift, products of ratios.
assert near([-0.5 + log(2), log(2)], [0.193, 0.693]) and near(exp(2), 7.39)
assert near([1.2**10, 1.1**8, 1.2 ** (1 / 8) - 1], [6.19, 2.14, 0.023])
assert near([exp(0.15), exp(0.3), exp(-4), exp(-3.7)], [1.16, 1.35, 0.0183, 0.0247])
# Conservative policy iteration for the robot and in the exercise.
X = 0.2 * (n[0] * 2.583 + n[1] * 2)
assert near([X, 0.2 * X / (3.2 * 2.583), X**2 / (6.4 * 2.583)], [2.06, 0.05, 0.256])
assert near([0.001 / 3.96, 0.01 / 7.92, 792 / 800], [0.00025, 0.00126, 1], 0.02)
# Comparison of two methods, remaining exercises.
a, b = np.array([10, 12, 14, 16, 18]), np.array([13, 15, 17, 19, 21])
se = sqrt(a.var(ddof=1) / 5 + b.var(ddof=1) / 5)
assert near([a.var(ddof=1), se, (b - a).mean() / se], [10, 2, 1.5])
assert near([0.75 / sqrt(0.1875), 0.25 / sqrt(0.1875)], [1.73, 0.577])
assert near([sig(1), 1 - sig(10)], [0.731, 4.54e-5]) and near(log(10) / 2, 1.15)
assert near([0.9405**24, 0.9405**12], [0.23, 0.48], 0.01) and near(1e6 / 1024, 977)
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Score-function gradients

**Fundamentals.** A policy chooses a binary action with probabilities $p$ and $1-p$. Only the first action gets reward 1. What is the expected reward?

**Follow-up.** Let $p=\sigma(\theta)=1/(1+e^{-\theta})$. Derive the expected score-function gradient for this reward and explain why a fixed baseline leaves it unchanged.

### Worked solutions

**Fundamentals.** It is $p\cdot1+(1-p)\cdot0=p$.

**Follow-up.** The score of the rewarded action is $d\log p/d\theta=p'/p=1-p$. It occurs with probability $p$, and its reward is 1, so it contributes $p(1-p)$ to the mean. The other action has the reward zero and contributes nothing. A fixed baseline $b$ subtracts $b$ times the mean score. The mean score is $p(1-p)+(1-p)(-p)=0$, because the probabilities always sum to 1. So the mean gradient does not change, only its variance.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

**Books and notes.** Sutton and Barto, *Reinforcement Learning: An Introduction*, chapter 13, derives the policy-gradient theorem and actor-critic methods. Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) covers policy optimization including TRPO and PPO. Agarwal, Jiang, Kakade and Sun, *Reinforcement Learning: Theory and Algorithms*, collects the convergence results. OpenAI's Spinning Up documentation is a clear practical introduction. Lehmann, ["The definitive guide to policy gradients in deep reinforcement learning"](https://arxiv.org/abs/2401.13662) (2024), is a recent overview with proofs and code.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter; the full papers were not read. None of their experiments was repeated. Many works of 2026 are preprints without review. Sentences about details inside a paper that its abstract does not mention come from the earlier edition or from our own derivations.

**Estimators and baselines.** Schulman et al., ["High-dimensional continuous control using generalized advantage estimation"](https://arxiv.org/abs/1506.02438) (2016); Nota and Thomas, ["Is the policy gradient a gradient?"](https://arxiv.org/abs/1906.07073) (2020); Che, Vasan and Mahmood, ["Correcting discount-factor mismatch in on-policy policy gradient methods"](https://arxiv.org/abs/2306.13284) (2023); Thomas, ["Bias in natural actor-critic algorithms"](https://proceedings.mlr.press/v32/thomas14.html) (2014, page with the abstract), who shows a related bias for natural actor-critics; Gu et al., ["Q-Prop"](https://arxiv.org/abs/1611.02247) (2017); Tucker et al., ["The mirage of action-dependent baselines in reinforcement learning"](https://arxiv.org/abs/1802.10031) (2018).

**Policies.** Huang and Ontañón, ["A closer look at invalid action masking in policy gradient algorithms"](https://arxiv.org/abs/2006.14171) (2020); Fujita and Maeda, ["Clipped action policy gradient"](https://arxiv.org/abs/1802.07564) (2018; [proceedings](https://proceedings.mlr.press/v80/fujita18a.html)); Chou, Maturana and Scherer, ["Improving stochastic policy gradients in continuous control with deep reinforcement learning using the Beta distribution"](https://proceedings.mlr.press/v70/chou17a.html) (2017, page with the abstract); He et al., ["Where entropy is measured matters"](https://arxiv.org/abs/2608.24488) (2026); Le Bail et al., ["On action-component subset ratios in PPO for factored action spaces"](https://arxiv.org/abs/2612.17781) (2026); Ahmed et al., ["Understanding the impact of entropy on policy optimization"](https://arxiv.org/abs/1811.11214) (2019); Peng et al., ["Advantage-weighted regression"](https://arxiv.org/abs/1910.00177) (2019).

**Actor-critic, TRPO and PPO.** Mnih et al., ["Asynchronous methods for deep reinforcement learning"](https://arxiv.org/abs/1602.01783) (2016); Huang et al., ["A2C is a special case of PPO"](https://arxiv.org/abs/2205.09123) (2022); Cobbe et al., ["Phasic policy gradient"](https://arxiv.org/abs/2009.04416) (2020); Schulman et al., ["Trust region policy optimization"](https://arxiv.org/abs/1502.05477) (2015) and ["Proximal policy optimization algorithms"](https://arxiv.org/abs/1707.06347) (2017); Engstrom et al., ["Implementation matters in deep policy gradients"](https://arxiv.org/abs/2005.12729) (2020); Ilyas et al., ["A closer look at deep policy gradients"](https://arxiv.org/abs/1811.02553) (2020); Andrychowicz et al., ["What matters in on-policy reinforcement learning?"](https://arxiv.org/abs/2006.05990) (2020), a study with more than 250,000 trained agents; Hsu, Mendler-Dünner and Hardt, ["Revisiting design choices in proximal policy optimization"](https://arxiv.org/abs/2009.10897) (2020), with three situations in which the standard form fails; Huang et al., ["The 37 implementation details of proximal policy optimization"](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (2022, page read as an extract, which is also the source of the statement that published comparisons do not show a reliable benefit of value clipping); Wang et al., ["Truly proximal policy optimization"](https://arxiv.org/abs/1903.07940) (2019); Xie et al., ["Simple policy optimization"](https://arxiv.org/abs/2401.16025) (2024); Colletti and Holzinger, ["KLip-PPO"](https://arxiv.org/abs/2606.23932) (2026).

**Theory.** Agarwal, Kakade, Lee and Mahajan, ["On the theory of policy gradient methods"](https://arxiv.org/abs/1908.00261) (2021); Bhandari and Russo, ["Global optimality guarantees for policy gradient methods"](https://arxiv.org/abs/1906.01786) (2024); Mei et al., ["On the global convergence rates of softmax policy gradient methods"](https://arxiv.org/abs/2005.06392) (2020) and ["Understanding the effect of stochasticity in policy optimization"](https://arxiv.org/abs/2110.15572) (2021); Li et al., ["Softmax policy gradient methods can take exponential time to converge"](https://arxiv.org/abs/2102.11270) (2021); Cen et al., ["Fast global convergence of natural policy gradient methods with entropy regularization"](https://arxiv.org/abs/2007.06558) (2021); Chen, Šiška and Szpruch, ["Global linear convergence of entropy-regularized softmax policy gradient beyond tabular MDPs"](https://arxiv.org/abs/2605.24939) (2026); Lan, ["Policy mirror descent for reinforcement learning"](https://arxiv.org/abs/2102.00135) (2022); Xiao, ["On the convergence rates of policy gradient methods"](https://arxiv.org/abs/2201.07443) (2022); Achiam et al., ["Constrained policy optimization"](https://arxiv.org/abs/1705.10528) (2017); Schulman, Chen and Abbeel, ["Equivalence between policy gradients and soft Q-learning"](https://arxiv.org/abs/1704.06440) (2017); Tomar et al., ["Mirror descent policy optimization"](https://arxiv.org/abs/2005.09814) (2020); Kuba, Schroeder de Witt and Foerster, ["Mirror learning"](https://arxiv.org/abs/2201.02373) (2022); Huang et al., ["PPO-Clip attains global optimality"](https://arxiv.org/abs/2312.12065) (2023); Dai, Liu and Wen, ["High-probability global convergence of stochastic PPO-Clip with regularized policy objectives"](https://arxiv.org/abs/2612.14570) (2026); Su et al., ["A closed-loop non-asymptotic convergence analysis of PPO with learned critics and clipping"](https://arxiv.org/abs/2610.10273) (2026); Cesani, Papini and Restelli, ["Variance-reduced policy gradient is nearly minimax-optimal"](https://arxiv.org/abs/2610.13692) (2026).

**Scale, memory and several agents.** Espeholt et al., ["IMPALA"](https://arxiv.org/abs/1802.01561) (2018); Berner et al., ["Dota 2 with large scale deep reinforcement learning"](https://arxiv.org/abs/1912.06680) (2019); Rudin et al., ["Learning to walk in minutes using massively parallel deep reinforcement learning"](https://arxiv.org/abs/2109.11978) (2021); Mayor et al., ["The impact of on-policy parallelized data collection on deep reinforcement learning networks"](https://arxiv.org/abs/2506.03404) (2025); Bharthulwar, Tao and Su, ["Staggered environment resets improve massively parallel on-policy reinforcement learning"](https://arxiv.org/abs/2511.21011) (2025); Ni, Eysenbach and Salakhutdinov, ["Recurrent model-free RL can be a strong baseline for many POMDPs"](https://arxiv.org/abs/2110.05038) (2022); Yu et al., ["The surprising effectiveness of PPO in cooperative, multi-agent games"](https://arxiv.org/abs/2103.01955) (2022); Moalla et al., ["No representation, no trust"](https://arxiv.org/abs/2405.00662) (2024); Ellis et al., ["Adam on local time"](https://arxiv.org/abs/2412.17113) (2024); Tan et al., ["Beyond the boundaries of proximal policy optimization"](https://arxiv.org/abs/2411.00666) (2024); Hamed et al., ["Rethinking the suitability of reinforcement learning algorithms under practical transfer constraints"](https://arxiv.org/abs/2607.17326) (2026); Sabatini, Li and Hutter, ["Bridging the gap"](https://arxiv.org/abs/2605.24975) (2026); Zhang, ["When do pathwise policy gradients beat REINFORCE?"](https://arxiv.org/abs/2612.28750) (2026); Ren et al., ["Diffusion policy policy optimization"](https://arxiv.org/abs/2409.00588) (2024); McAllister et al., ["Flow matching policy gradients"](https://arxiv.org/abs/2507.21053) (2025).

**Language models.** Shao et al., ["DeepSeekMath"](https://arxiv.org/abs/2402.03300) (2024) for GRPO; Ahmadian et al., ["Back to basics"](https://arxiv.org/abs/2402.14740) (2024); Kazemnejad et al., ["VinePPO"](https://arxiv.org/abs/2410.01679) (2024); Hu et al., ["REINFORCE++"](https://arxiv.org/abs/2501.03262) (2025); Yu et al., ["DAPO"](https://arxiv.org/abs/2503.14476) (2025); Liu et al., ["Understanding R1-Zero-like training"](https://arxiv.org/abs/2503.20783) (2025) for Dr. GRPO; MiniMax, ["MiniMax-M1"](https://arxiv.org/abs/2506.13585) (2025) for CISPO; Zheng et al., ["Group sequence policy optimization"](https://arxiv.org/abs/2507.18071) (2025); Qi et al., ["Rethinking the trust region in LLM reinforcement learning"](https://arxiv.org/abs/2602.04879) and ["Best practice critic optimization"](https://arxiv.org/abs/2608.23566) (2026); Li et al., ["BandPO"](https://arxiv.org/abs/2603.04918) (2026); Mao et al., ["Beyond uniform token-level trust region in LLM reinforcement learning"](https://arxiv.org/abs/2606.10968) (2026); Li et al., ["EPIC"](https://arxiv.org/abs/2610.29999) (2026); Huang et al., ["Towards better training signal: advantage clipped policy optimization"](https://arxiv.org/abs/2609.36816) (2026); Shan et al., ["Proximal actor-critic"](https://arxiv.org/abs/2612.10857) (2026); Huang, Jiang, Kakade and Malladi, ["A theory of policy optimization in post-training"](https://arxiv.org/abs/2611.14467) (2026); Li, ["Where does the entropy go?"](https://arxiv.org/abs/2612.19194) (2026). Ouyang et al., "InstructGPT" (2022), describes PPO on language models.

**Evaluation.** Henderson et al., ["Deep reinforcement learning that matters"](https://arxiv.org/abs/1709.06560) (2018); Agarwal et al., ["Deep reinforcement learning at the edge of the statistical precipice"](https://arxiv.org/abs/2108.13264) (2021); Patterson et al., ["Empirical design in reinforcement learning"](https://arxiv.org/abs/2304.01315) (2023).

**Not opened again for this edition,** and cited from the earlier one or from the textbooks: Williams, "Simple statistical gradient-following algorithms" (1992); Borkar (1997) on stochastic approximation with two time scales; Sutton et al., "Policy gradient methods for reinforcement learning with function approximation" (2000); Konda and Tsitsiklis, "Actor-critic algorithms" (2000); Kakade, "A natural policy gradient" (2002); Kakade and Langford (2002).

**Programs.** All programs ran on a CPU with PyTorch 2.8. The comparison of PPO versions uses two small tasks, networks with two layers of 32 units and 16 agents per version. With another number of threads or another version of PyTorch the single numbers can change. The search for the learning rates is not part of the printed program; it calls the same function with seed 1, 8 agents and the five rates.

**Reported questions.** They come from PracHub: [PPO and Transformer basics](https://prachub.com/interview-questions/explain-ppo-and-transformer-basics) (XPeng), [design and train a PPO pipeline](https://prachub.com/interview-questions/design-and-train-a-ppo-pipeline) (XPeng), and [debug a GRPO training loop and explain ratios](https://prachub.com/interview-questions/debug-a-grpo-training-loop-and-explain-ratios) (Anthropic). We saw them as summaries of the pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
