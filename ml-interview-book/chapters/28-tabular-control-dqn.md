# Tabular control and deep Q-learning

A delivery robot does not know how its battery behaves. Nobody has given it a table of probabilities. Each morning it tries something, and in the evening it knows a little more. How should it turn single days into better decisions? And how much should it try out, when every experiment costs money?

This is the problem of **control**: finding a good way to act from experience alone. The most famous answer is *Q-learning*. It keeps one number for each situation and each action, and corrects one of them after each step. With a neural network in place of the table it becomes *deep Q-learning*, the method that learned to play Atari games from the pictures on the screen. The rule itself fits into one line. The rest of the chapter explains what can go wrong with that line, how large each effect is, and which remedy helps against which effect.

**What you should know.** Chapter 27 introduces states, actions, rewards, the discount and temporal-difference learning. We repeat briefly what we need. The *return* is the sum of the coming rewards, where a reward $k$ steps later is multiplied by $\gamma^k$, with a number $\gamma$ between 0 and 1. A *policy* is a rule for choosing actions. The *action value* $Q^\pi(s,a)$ is the mean return if we take the action $a$ in the state $s$ and follow the policy $\pi$ afterwards. The largest values that any policy can reach are written $Q^\ast$. Whoever knows $Q^\ast$ can act perfectly without knowing the world: take the action with the largest number.

## Tabular control

### The robot, now without a manual

We continue with the robot of Chapter 27. Its battery is *full* (F) or *low* (L). Each day it can *deliver* or *charge*. Delivering with a full battery earns 7 euros, and in the evening the battery is full or low with probability $1/2$ each. Delivering with a low battery is a gamble. With probability $1/2$ it earns 7 euros and the battery is still low. With probability $1/2$ the robot stops in the street, which costs 1 euro and ends the job. Charging earns nothing and always leads to a full battery. The discount is $\gamma=0.8$.

With this description one can calculate the best values. Chapter 27 did so:

| battery | deliver | charge |
|---|---:|---:|
| full | 25 | 20 |
| low | 11 | 20 |

So the robot should deliver with a full battery and charge with a low one. In this chapter the robot does not have the description. It has only its diary: battery, action, income, battery of the next morning. We want to reach the same table from the diary.

Two things are new compared with Chapter 27, where we estimated the value of a *given* policy. First, the robot must learn values of actions and not of states, because without a model the value of a state does not tell it what to do. Second, the policy changes while it learns. Better numbers lead to other actions, and other actions lead to other data.

### SARSA

Suppose the table at the moment contains these guesses:

| battery | deliver | charge |
|---|---:|---:|
| full | 20 | 14 |
| low | 8 | 15 |

The robot has a full battery, delivers, earns 7, and finds a low battery the next morning. It decides to deliver again. What have we learned about "full, deliver"? We know the first reward. For the rest we use our own guess of what follows. The robot is now in "low, deliver", which we believe is worth 8. So the new evidence for "full, deliver" is $7+0.8\cdot8=13.4$. This number is called the **target**. The old guess was 20, so we move it a little towards 13.4.

In general, let $r$ be the reward, $s'$ the next state and $a'$ the action that is actually chosen there. The target is $y=r+\gamma Q(s',a')$. If the job has ended, nothing follows, and $y=r$. We go a fraction $\alpha$ of the way from the old value to the target, where the *step size* $\alpha$ lies between 0 and 1:

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma Q(s',a')-Q(s,a)\big].
```

The bracket is the *temporal-difference error* (TD error), the amount by which the evidence differs from the guess. With $\alpha=0.1$ the value 20 becomes $20+0.1(13.4-20)=19.34$. The rule uses state, action, reward, next state and next action, and is therefore called **SARSA** (Rummery and Niranjan, 1994).

What does SARSA learn? The next action comes from the robot's real behaviour, including its experiments. So the table approaches the values of the policy that the robot *follows*, with all its deliberate mistakes. A method that learns about the policy that produces its data is called **on-policy**.

**Expected SARSA.** The target above depends on the luck of one choice. If the robot had decided to charge, we would have obtained $7+0.8\cdot15=19$. But we know the probabilities of its choices, since we wrote its program. Suppose it takes the action with the larger value with probability 0.9 and the other one with 0.1. Then the mean value of the next morning is $0.9\cdot15+0.1\cdot8=14.3$, and the target is $7+0.8\cdot14.3=18.44$. In general we replace $Q(s',a')$ by $\sum_{a'}\pi(a'\mid s')Q(s',a')$. For a given next state this has the same mean as SARSA's target, and the luck of the choice is gone. The luck of the reward and of the next state remains. The price is a sum over the actions, which is cheap if there are few.

### Q-learning

Experiments are necessary now, but the robot will not make them forever. We would like to know the values for a robot that acts perfectly from tomorrow on. **Q-learning** (Watkins, 1989) makes one small change. In the target it uses the best value of the next state, no matter what the robot really does there:

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big].
```

In our example, the target is $7+0.8\cdot\max(8,15)=19$, although the robot chose to deliver on that morning.

Which table does this rule approach? Take the mean of the target over the luck of one step. Let $R(s,a)$ be the mean reward and $P(s'\mid s,a)$ the probability of the next state. Then

```math
\mathbb E\left[r+\gamma\max_{a'}Q(s',a')\mid s,a\right]
=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a').
```

The right side is the Bellman optimality operator $T^\ast$ of Chapter 27, applied to the table. For a terminal state the maximum counts as zero. The table $Q^\ast$ is the only one that satisfies $T^\ast Q=Q$. So each update is a small, noisy step from $Q$ towards $T^\ast Q$, and $T^\ast Q$ is closer to $Q^\ast$ than $Q$ is.

The policy that acts is called the **behaviour policy**. The policy about which we learn is the **target policy**, here "always take the best action". In Q-learning the two may differ, so the method is **off-policy**. Chapter 27 needed ratios of probabilities to correct for such a difference. Why does Q-learning need none? The update answers the question "what is it worth to take $a$ in $s$?" It does not matter who chose $a$. After that the target continues with an action that the update chooses itself, by looking through all of them. No recorded action is used as a sample of the target policy, so nothing has to be corrected. This is why Q-learning can learn from old diaries, from another robot, or from a memory of a million past steps.

**What must hold for convergence?** For a finite table, bounded rewards and $\gamma< 1$, the values converge to $Q^\ast$ with probability 1 under two conditions. Each pair of state and action must be tried infinitely often. And the step sizes at the visits of each pair must have an infinite sum but a finite sum of squares. For example, $\alpha_n=1/n$ at the $n$-th visit has both properties. The infinite sum allows the value to travel any distance from a bad start. The finite sum of squares makes the noise fade. We prove the main steps in "Why tabular Q-learning converges", and "Step sizes and sample complexity" shows that $1/n$ is allowed and nevertheless a terrible choice.

**Quick exercise.** The current estimate is $Q(s,a)=4$. The reward is 1, the successor is nonterminal, $\gamma=0.9$, and $\alpha=0.5$. At the next state the two action estimates are 2 and 6, with the behavior policy choosing the action valued at 2. What are the updated estimates?

**Solution.** SARSA uses target $1+0.9\cdot2=2.8$ and updates to $4+0.5(2.8-4)=3.4$. Q-learning uses target $1+0.9\cdot6=6.4$ and updates to $4+0.5(6.4-4)=5.2$. If the successor is terminal, both targets are 1 and both updates give 2.5.

```python
# The battery robot again (Chapter 27), and four ways to learn action values from days.
import numpy as np
F, L, END = 0, 1, 2                      # full battery, low battery, job over
DELIVER, CHARGE = 0, 1
GAMMA, EPS = 0.8, 0.2

def day(s, a, rng):
    """One day of the robot: reward and next state."""
    if a == CHARGE:
        return 0.0, F
    if s == F:
        return 7.0, F if rng.random() < 0.5 else L
    return (7.0, L) if rng.random() < 0.5 else (-1.0, END)

def probabilities(q, eps):
    """Epsilon-greedy: a random action with probability eps, else the best one."""
    p = np.full(len(q), eps / len(q))
    p[q.argmax()] += 1 - eps
    return p

def learn(method, days=40_000, seed=0, eps=EPS):
    rng = np.random.default_rng(seed)
    Q, visits = np.zeros((2, 3, 2)), np.zeros((2, 3, 2))   # two tables for double Q

    def behave(s):                               # epsilon-greedy on the learned values
        if rng.random() < eps:
            return int(rng.integers(2))
        value = Q[0, s] + Q[1, s] if method == "double" else Q[0, s]
        return int(value.argmax())

    s, a = F, behave(F)
    for _ in range(days):
        r, s2 = day(s, a, rng)
        a2 = behave(s2)
        k = int(rng.integers(2)) if method == "double" else 0
        if s2 == END:
            future = 0.0
        elif method == "sarsa":
            future = Q[0, s2, a2]
        elif method == "expected":
            future = probabilities(Q[0, s2], eps) @ Q[0, s2]
        elif method == "q":
            future = Q[0, s2].max()
        else:                                    # one table selects, the other judges
            future = Q[1 - k, s2, Q[k, s2].argmax()]
        visits[k, s, a] += 1
        step = visits[k, s, a] ** -0.7
        Q[k, s, a] += step * (r + GAMMA * future - Q[k, s, a])
        if s2 == END:                            # a new job begins with a full battery
            s2 = F
            a2 = behave(F)
        s, a = s2, a2
    return (Q.mean(0) if method == "double" else Q[0])[:2]

def exact(eps):
    """Repeat the Bellman equation of the best epsilon-greedy policy."""
    q = np.zeros((3, 2))
    for _ in range(500):
        v = np.array([probabilities(q[s], eps) @ q[s] for s in (F, L)] + [0.0])
        q = np.array([[7 + GAMMA * (v[F] + v[L]) / 2, GAMMA * v[F]],
                      [3 + GAMMA * v[L] / 2, GAMMA * v[F]], [0, 0]])
    return q[:2]

print("exact, greedy later:    ", exact(0.0).round(2).tolist())
print("exact, exploring later: ", exact(EPS).round(2).tolist())
for method in ("sarsa", "expected", "q", "double"):
    tables = np.array([learn(method, seed=k) for k in range(5)])
    print("%-9s" % method, tables.mean(0).round(2).tolist(),
          "largest spread %.2f" % tables.std(0).max())
```

The robot in this program makes a random choice on 20 percent of the days, so it charges or delivers against its own opinion on 10 percent. After a breakdown a new job starts with a full battery. The first two lines are exact. The others are learned from 40,000 days, averaged over five robots.

| | full, deliver | full, charge | low, deliver | low, charge |
|---|---:|---:|---:|---:|
| exact, if it explores forever | 22.60 | 17.69 | 9.76 | 17.69 |
| SARSA | 22.52 | 17.65 | 9.45 | 17.66 |
| expected SARSA | 22.56 | 17.66 | 9.39 | 17.66 |
| exact, if it acts perfectly later | 25 | 20 | 11 | 20 |
| Q-learning | 24.99 | 19.99 | 10.61 | 19.99 |
| double Q-learning | 24.98 | 19.99 | 11.41 | 19.99 |

SARSA finds the values of the exploring robot, Q-learning those of the perfect one, from the same kind of diary. The column "low, deliver" is less accurate. The robot rarely takes this action, and its outcome is the noisiest. Tables are good where we have been often. (Double Q-learning is explained below.)

### Learning while falling: the cliff

**Cliff walking** (Sutton and Barto) shows when the difference matters for behaviour. An agent walks on a grid of 4 by 12 squares from the lower left corner to the lower right corner. Each step costs 1. Between the two corners lies a cliff. Whoever steps into it pays 100 and starts again.

The shortest path runs directly along the edge. With $\epsilon$-greedy exploration (a random action with the small probability $\epsilon$) this is dangerous, because a random step can go over the edge. Q-learning learns the values of a walker that will never stumble. For such a walker the edge is best, so it learns the edge path, and while it still explores, it falls now and then. SARSA learns the values of a walker that stumbles, and for this walker the edge is a bad place. It goes further inside. During learning SARSA collects more reward. The path that Q-learning has found is better on the day when exploration is switched off.

So the question "which one is better?" has no answer without a second question: will the final agent still make random steps? If it will, for example because its motors are unreliable, let the training contain this randomness and use SARSA, or put the randomness into the environment. If it will not, Q-learning asks the right question. The program is in the "Implementation laboratory".

### Longer steps: $n$-step SARSA and tree backup

One-step targets carry news slowly. If a reward comes at the end of a path of ten squares, the first visit changes only the last square before it, the second visit the last two, and so on. As in Chapter 27, we can use $n$ real rewards before we trust the table. For action values, **$n$-step SARSA** has the target

```math
G=r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^{n-1}r_{t+n}+\gamma^nQ(s_{t+n},a_{t+n}).
```

*By hand.* Three days of the diary: full, deliver, 7; low, deliver, 7; low, charge, 0; now the battery is full and the robot delivers. With the table above, two steps give $7+0.8\cdot7+0.64\cdot15=22.2$, and three steps give $7+5.6+0+0.512\cdot20=22.84$.

Now look closely at the second day. With a low battery the robot delivered and was lucky. A greedy robot would have charged. If we want the values of the *greedy* policy, this day must not count, because the greedy policy would never have lived it. This is the point where longer returns lose the advantage of Q-learning. The actions $a_{t+1},a_{t+2},\ldots$ are now used as samples of the target policy, and they were chosen by somebody else.

There are three honest ways out and one popular shortcut. *Importance ratios* weight each later step with $\pi(a\mid s)/\mu(a\mid s)$, where $\mu$ is the behaviour policy. They are right on average and noisy. *Cutting* stops the sum at the first action that the greedy policy would not take, and uses the maximum there. This is Watkins's Q($\lambda$). The third way is **tree backup**. At each later state it uses the table for all actions that were *not* taken, and the longer return only for the action that was taken, each with its probability under the target policy:

```math
G_t=r_{t+1}+\gamma\Big[\sum_{a\ne a_{t+1}}\pi(a\mid s_{t+1})Q(s_{t+1},a)+\pi(a_{t+1}\mid s_{t+1})\thinspace G_{t+1}\Big].
```

It needs no ratios and not even the behaviour probabilities. *By hand,* for a target policy that takes the better action with probability 0.9: on the second morning, charging was not taken and contributes $0.9\cdot15=13.5$. Delivering was taken, with probability 0.1 under the target policy. Its own return is $7+0.8\cdot14.3=18.44$. So the two-step target is $7+0.8(13.5+0.1\cdot18.44)=19.275$. For the greedy target policy the probability is 0, the branch is cut at once, and we are back at the one-step target 19.

```python
# Targets for the first step of one recorded week, with a fixed table Q.
import numpy as np
table = np.array([[20.0, 14.0], [8.0, 15.0], [0.0, 0.0]])   # rows F, L, END
states = [F, L, L, F]
actions = [DELIVER, DELIVER, CHARGE, DELIVER]
income = [7.0, 7.0, 0.0]

def soft(s, eps):
    return probabilities(table[s], eps)

def n_step(t, n, last="sarsa", eps=0.2):
    """n recorded rewards, then the table."""
    g = sum(GAMMA**k * income[t + k] for k in range(n))
    s, a = states[t + n], actions[t + n]
    end = {"sarsa": table[s, a], "expected": soft(s, eps) @ table[s],
           "max": table[s].max()}[last]
    return g + GAMMA**n * end

def tree(t, n, eps):
    """Tree backup: only the taken branch is followed further, the others use Q."""
    s2, a2 = states[t + 1], actions[t + 1]
    p = soft(s2, eps)
    if n == 1:
        return income[t] + GAMMA * p @ table[s2]
    others = p @ table[s2] - p[a2] * table[s2, a2]
    return income[t] + GAMMA * (others + p[a2] * tree(t + 1, n - 1, eps))

for last in ("sarsa", "expected", "max"):
    print("%-8s" % last, [round(n_step(0, n, last), 3) for n in (1, 2, 3)])
for eps in (0.2, 0.0):
    print("tree, eps %.1f" % eps, [round(tree(0, n, eps), 3) for n in (1, 2, 3)])
assert np.isclose(n_step(0, 1), 13.4) and np.isclose(n_step(0, 1, "max"), 19)
assert np.isclose(tree(0, 3, 0.0), n_step(0, 1, "max"))    # greedy target: cut at once
```

| rewards used | 1 | 2 | 3 |
|---|---:|---:|---:|
| SARSA | 13.40 | 22.20 | 22.84 |
| last value averaged (expected) | 18.44 | 21.75 | 22.53 |
| last value maximal (uncorrected Q) | 19.00 | 22.20 | 22.84 |
| tree backup, exploring target policy | 18.44 | 19.28 | 19.31 |
| tree backup, greedy target policy | 19.00 | 19.00 | 19.00 |

The shortcut is the third line: use $n$ recorded rewards, then the maximum, and ignore that the later actions were not greedy. Here the target is too high, because one of the recorded actions was a lucky gamble. It could as well be too low. This *uncorrected* $n$-step target is what most deep agents use, and we will see why they get away with it.

Tree backup has its price, too. If the behaviour differs much from the target policy, the branch probabilities are small, and the long return is cut to a short one. De Asis et al. (2018) join both ideas in one algorithm, $Q(\sigma)$, whose parameter $\sigma$ moves between full sampling (SARSA) and pure expectation (tree backup). Retrace (Chapter 27) cuts with $\lambda\min(1,\rho)$, where $\rho$ is the ratio, and so keeps long returns when the data are nearly on-policy.

### Exploration

An agent that always takes the action with the largest value can stay stupid forever. Imagine a robot that starts with zeros in the table, tries "deliver" once with a low battery and earns 7. Now this action has a positive value, charging still has 0, and the robot never learns that charging is better. It must sometimes choose an action that looks worse, *because it could be better than it looks*. This is **exploration**. Using what we know is **exploitation**.

**$\epsilon$-greedy.** With probability $\epsilon$ choose a random action, otherwise the best one. (In some programs the random choice is made among all actions, so the best one can be drawn, too. In others only among the rest. Say which.) It is simple, never stops trying, and needs no scale. Its weakness is that it has no preference. An action that has failed a thousand times is tried as often as one that is almost as good as the best.

If $\epsilon$ stays constant, the behaviour never becomes optimal. If it falls to zero too fast, some pairs are visited too rarely. A schedule that tries each pair infinitely often and becomes greedy in the limit is called **GLIE** (greedy in the limit with infinite exploration), for example $\epsilon=1/n$ with $n$ the number of visits to the state. With GLIE and suitable step sizes, SARSA converges to $Q^\ast$, too, because the policy that it evaluates becomes the greedy one.

**Softmax** (Boltzmann) exploration chooses $a$ with probability proportional to $\exp(Q(s,a)/\tau)$. The *temperature* $\tau$ has the unit of the values. *By hand,* with the values 8 and 15 and $\tau=5$: the ratio of the probabilities is $\exp(7/5)=4.06$, so the better action gets $4.06/5.06=0.80$. With $\tau=1$ it is 0.999. Bad actions are now avoided more than nearly good ones. But a temperature that suits one game is useless in another with rewards a hundred times larger, and even in one game the differences between the values grow during learning.

**Optimism.** Fill the table with numbers that are higher than anything possible. Every action that has been tried disappoints, so the untried ones look better, and the agent tries everything without any random choice. Because the maximum passes the optimism on through the targets, even a state that *leads to* unknown actions looks attractive. This is the key difference to random trying, and "Exploration needs direction" makes it exact. The optimism is used up, however. When it is gone, the agent never looks again, even if the world has changed or if a few unlucky trials have ruined the reputation of a good action.

**Bonuses for rare actions.** Let $N(s,a)$ be the number of visits. *Upper confidence bounds* (UCB) choose the action with the largest $Q(s,a)+c\sqrt{\ln t/N(s,a)}$. The added part is a plausible error of an average of $N$ values, so we act as if each action were as good as it could still be. In a problem with several states there are two places for such a bonus, and they are not equivalent. If it is added only when choosing, it pays attention to actions that are rare *here*. If $c/\sqrt{N(s,a)}$ is added to the *reward in the target*, it flows backwards like money. States from which one can reach rare actions become attractive, and the agent plans its way to them. The bonus must also be large for pairs that have never been visited. If untried pairs keep the value 0 while tried ones receive bonuses, the agent repeats what it knows. So one starts with an optimistic table and lets the bonus replace the optimism.

**Posterior sampling.** Keep a probability distribution over possible worlds, given the diary. Draw one world from it, calculate the best policy for this world, and follow it for a while. Then draw again. In the beginning the drawn worlds differ greatly, so the agent tries different *plans* and not only different single actions. Later the worlds agree, and the exploration ends by itself. This is *posterior sampling for reinforcement learning* (PSRL; Osband, Russo and Van Roy, 2013). Chapter 31 treats the version for one state, Thompson sampling.

**A comparison.** We test six rules in two worlds of seven states. The *lock* has a code. In each state one of two actions advances, with a success probability of 0.8. A failure or the wrong action leads back to the start. The last step pays 10, and the wrong action pays 0.1 as a small comfort. The *hill* is easy: the agent walks left or right, and each place pays its height. For each rule we try four settings on one set of random numbers, take the best one and measure it on another set.

```python
# Six rules of exploration in two small worlds, 60 runs side by side. The setting of
# each rule is chosen on one set of random numbers and judged on another.
import numpy as np

def lock(n=7, works=0.8):
    """The right action advances in 80 percent of the cases; else back to the start."""
    P, R = np.zeros((n, 2, n)), np.zeros((n, 2))
    for s in range(n):
        good = (s * 5 // 3) % 2                      # an irregular code
        P[s, good, (s + 1) % n] = works
        P[s, good, 0] += 1 - works
        P[s, 1 - good, 0] = 1
        R[s, 1 - good] = 0.1                         # small comfort for giving up
    R[n - 1, (n - 1) * 5 // 3 % 2] = 10 * works
    return P, R

def hill(n=7):
    """Walk left or right; every place pays its height."""
    P, R = np.zeros((n, 2, n)), np.zeros((n, 2))
    for s in range(n):
        P[s, 0, max(s - 1, 0)] = P[s, 1, min(s + 1, n - 1)] = 1
        R[s] = s / (n - 1)
    return P, R

def play(world, rule, c, steps=3000, runs=60, g=0.95, seed=0):
    rng = np.random.default_rng(seed)
    P, R = world
    S, A = R.shape
    b = np.arange(runs)
    top = R.max() / (1 - g)
    start = {"optimistic start": c * top, "bonus in the target": top}.get(rule, 0.0)
    Q = np.full((runs, S, A), start)
    N = np.zeros((runs, S, A))
    seen = np.zeros((runs, S, A, S))                 # counts of transitions
    paid = np.zeros((runs, S, A))
    s, total = np.zeros(runs, int), np.zeros(runs)
    for t in range(steps):
        value = Q[b, s] + 1e-9 * rng.random((runs, A))
        if rule == "softmax":
            value = value / c + rng.gumbel(size=(runs, A))   # samples exp(Q / c)
        if rule == "UCB on the choice":
            value = value + c * np.sqrt(np.log(t + 1) / (N[b, s] + 0.01))
        a = value.argmax(1)
        if rule == "epsilon-greedy":
            a = np.where(rng.random(runs) < c, rng.integers(A, size=runs), a)
        s2 = (P[s, a].cumsum(1) > rng.random((runs, 1))).argmax(1)
        r = R[s, a] + rng.normal(0, 0.1, runs)
        total += R[s, a]
        N[b, s, a] += 1
        if rule == "posterior sampling":         # sample a world, solve it, act in it
            seen[b, s, a, s2] += 1
            paid[b, s, a] += r
            if t % 20 == 0:
                p = rng.gamma(seen + c)
                p = p / p.sum(-1, keepdims=True)
                mean = paid / (N + 0.01)
                q_r = mean + rng.normal(size=mean.shape) / np.sqrt(N + 0.01)
                for _ in range(60):
                    Q = q_r + g * np.einsum("bsat,bt->bsa", p, Q.max(-1))
        else:
            bonus = c / np.sqrt(N[b, s, a]) if rule == "bonus in the target" else 0.0
            step = np.maximum(N[b, s, a] ** -0.7, 0.05)
            Q[b, s, a] += step * (r + bonus + g * Q[b, s2].max(-1) - Q[b, s, a])
        s = s2
    return total / steps


RULES = {"epsilon-greedy": (0.01, 0.03, 0.1, 0.3), "softmax": (0.1, 0.5, 2, 5),
         "UCB on the choice": (0.3, 1, 5, 20), "optimistic start": (0.03, 0.1, 0.3, 1),
         "bonus in the target": (0.01, 0.1, 1, 5),
         "posterior sampling": (0.03, 0.1, 0.3, 1)}


def best_pay(P, R, g=0.95):
    """Long-run pay per step of the best policy."""
    q = np.zeros(R.shape)
    for _ in range(2000):
        q = R + g * P @ q.max(1)
    s, a = np.arange(len(R)), q.argmax(1)
    share = np.linalg.matrix_power(0.5 * np.eye(len(R)) + 0.5 * P[s, a], 5000)[0]
    return share @ R[s, a]

for name, world in (("lock", lock()), ("hill", hill())):
    best = best_pay(*world)
    for rule, settings in RULES.items():
        c = max(settings, key=lambda c: play(world, rule, c, seed=1).mean())
        pay = play(world, rule, c, seed=2) / best
        print("%s  %-20s setting %-5g share of the best pay %.2f, worst tenth %.2f"
              % (name, rule, c, pay.mean(), np.quantile(pay, 0.1)))
```

| share of the best possible pay | lock | chosen setting | hill | chosen setting |
|---|---:|---:|---:|---:|
| $\epsilon$-greedy | 0.18 | 0.03 | 0.88 | 0.3 |
| softmax | 0.19 | 0.1 | 0.88 | 2 |
| UCB, only when choosing | 0.21 | 20 | 0.97 | 5 |
| optimistic start | 0.91 | 0.03 | 1.00 | 1 |
| optimistic start and bonus in the target | 0.49 | 0.01 | 1.00 | 0.01 |
| posterior sampling | 0.89 | 0.03 | 0.95 | 1 |

In the lock, the first three rules earn little more than the comfort of 0.1 per step, which corresponds to a share of 0.18. They hardly ever see the treasure. Rules that carry the attraction of the unknown backwards through the values find it. On the hill all rules work, because each step up is rewarded at once. Two warnings are in the table as well. The best setting of the optimistic start is 0.03 in one world and 1 in the other, so its success depends on knowing the size of the rewards. And the theoretically cleaner method with a bonus is slower here than plain optimism with a well-chosen start, since it begins with the largest possible value everywhere and needs time to unlearn it.

Exploration, then, is about gathering information and not about randomness. Random trying works when good behaviour is only a few random steps away, and in many practical tasks it is. When a reward comes only after a long sequence of right actions, the chance to meet it by accident shrinks exponentially with the length. Then we need one of four things: bonuses for novelty (Chapters 31 and 152), a way to return to promising places before exploring further (Go-Explore; Ecoffet et al., 2019), demonstrations by an expert, or a better reward. For networks there is a cheap middle way: when a random action is drawn, repeat it for a random number of steps. Dabney et al. (2020) report that this improves exploration on a large set of domains. A walker that takes ten random steps in *one* direction gets much further than one that trembles.

**How good can exploration be? Two measures.** The **regret** after $T$ steps is the reward that a perfect agent would have collected minus the reward that ours has collected. An agent with constant $\epsilon$ loses something in each step, so its regret grows in proportion to $T$. A good learner has a regret that grows more slowly, for example like $\sqrt T$, so its mean loss per step goes to zero. For tasks with episodes of $H$ steps, $S$ states and $A$ actions, Jin et al. (2018) proved for Q-learning with an upper-confidence bonus a regret of order $\sqrt{H^3SAT}$ up to logarithms, where $T$ is the total number of steps. This was an answer to an open question: a method without a model can explore efficiently. The second measure is the **sample complexity of exploration** (PAC): with high probability, on how many steps does the agent behave noticeably worse than the best policy? An algorithm is called PAC-MDP if this number grows only polynomially with $S$, $A$, $1/\varepsilon$ and $1/(1-\gamma)$. The first measure adds up small losses, the second counts bad days.

### Overestimation and double Q-learning

Q-learning has a built-in optimism that nobody ordered. Suppose ten levers all pay 0 on average. We try each a few times. By luck some averages lie above 0 and some below. The largest of the ten averages is almost surely above 0. Q-learning takes exactly this largest number and reports it to the previous state as "what I can get there".

Formally, let $\hat Q(s',a)=Q(s',a)+\varepsilon_a$, where the errors $\varepsilon_a$ have the mean 0. A maximum of averages is never larger than the average of the maximum, since in each case the maximum is at least as large as any fixed entry. This is Jensen's inequality for the convex function "max":

```math
\mathbb{E}\big[\max_a\hat Q(s',a)\big]\ge\max_a\mathbb{E}\big[\hat Q(s',a)\big]=\max_aQ(s',a).
```

How large is the difference? For $K$ actions with equal true values and independent normal errors with standard deviation $\sigma$, it is about $\sigma\sqrt{2\ln K}$ for large $K$. For ten actions the exact number is $1.54\sigma$. (The formula gives $2.15\sigma$, so it is only a rough guide for small $K$.) It grows with the noise and slowly with the number of actions. The error then travels. The previous state also takes a maximum, and passes on its own surplus together with what it has received. "Maximization bias on two actions" calculates the total.

If all values were too high by the same amount, no decision would change. The harm comes from differences. Actions with noisy values, or with many noisy followers, get a larger surplus, and the agent runs after them.

**Double Q-learning** (van Hasselt, 2010) removes the cause. The problem is that the same luck is used twice: it makes a lever look best, and it is then reported as the lever's value. So keep two tables, $Q_A$ and $Q_B$, that learn from different steps. One selects the action, the other says what it is worth:

```math
Q_A(s,a)\leftarrow Q_A(s,a)+\alpha\big[r+\gamma Q_B\big(s',\arg\max_{a'}Q_A(s',a')\big)-Q_A(s,a)\big].
```

A coin decides in each step which table learns, and the roles are swapped for the other. *By hand.* Let $Q_A$ of the next state be $(5,8)$ and $Q_B$ be $(6,4)$, with $r=1$ and $\gamma=0.9$. Q-learning with table A would use $1+0.9\cdot8=8.2$. Double Q-learning selects the second action, because 8 is larger than 5, and asks B, which says 4. The target is $1+0.9\cdot4=4.6$.

If both tables are independent, B's opinion about the selected lever is right on average. But the selected lever may not be the best one. So the mean of the target is at most the true maximum, and usually below it. Overestimation is replaced by a milder underestimation. "Why the double estimator tends to underestimate" gives the calculation.

**Is this always better?** Here is a test with a surprise. The agent stands between two doors. "Stop" pays 0. "Go" leads to a room with ten levers, all with the same mean payment plus noise of standard deviation 1. In the first version the mean is −0.1, so one should stop. This is the well-known example of Sutton and Barto. In the second version we change the sign, and one should go.

```python
# Two doors. "Stop" pays 0. "Go" leads to a room with ten levers that all pay the same
# on average, plus noise. Q-learning and double Q-learning, 4,000 runs side by side.
import numpy as np

def two_doors(mean, double, episodes=300, runs=4000, eps=0.1, step=0.1, seed=0):
    rng = np.random.default_rng(seed)
    row = np.arange(runs)
    door = np.zeros((2, runs, 2))                    # tables 0 and 1; actions stop, go
    lever = np.zeros((2, runs, 10))
    went = np.zeros((episodes, runs))
    if not double:                                   # both names point to one table
        door, lever = door[:1], lever[:1]
    n = len(door)

    def choose(table):
        value = table.sum(0) + 1e-9 * rng.random(table.shape[1:])   # random ties
        guess = rng.integers(value.shape[1], size=runs)
        return np.where(rng.random(runs) < eps, guess, value.argmax(1))

    for e in range(episodes):
        d, a = choose(door), choose(lever)
        go = d == 1
        went[e] = go
        k = rng.integers(n, size=runs)               # the table that learns
        other = (k + 1) % n                          # the table that judges
        best = lever[k, row, :].argmax(1)
        target = np.where(go, lever[other, row, best], 0.0)
        door[k, row, d] += step * (target - door[k, row, d])
        pay = rng.normal(mean, 1, runs)
        i, t, b = row[go], k[go], a[go]
        lever[t, i, b] += step * (pay[go] - lever[t, i, b])
    return went.mean(1), door.mean(0)[:, 1].mean()

for mean in (-0.1, 0.1):
    for double in (False, True):
        went, value = two_doors(mean, double)
        print("levers pay %+.1f, %-6s go: episodes 1-50 %.2f, 251-300 %.2f, Q(go) %+.3f"
              % (mean, "double" if double else "single", went[:50].mean(),
                 went[250:].mean(), value))
```

| share of episodes with "go" | episodes 1–50 | episodes 251–300 |
|---|---:|---:|
| levers pay −0.1 (stop is right): Q-learning | 0.86 | 0.12 |
| levers pay −0.1: double Q-learning | 0.29 | 0.07 |
| levers pay +0.1 (go is right): Q-learning | 0.89 | 0.60 |
| levers pay +0.1: double Q-learning | 0.40 | 0.14 |

In the first version Q-learning runs into the trap in 86 percent of the early episodes, and double Q-learning avoids it. In the second version double Q-learning is the one that fails. It underestimates the room and stays away from it, and since it stays away, it does not learn better. The optimism of the maximum works here as free exploration. So overestimation is not harmful in itself. It is harmful where the uncertain region is bad, and helpful where it is good. Lan et al. (2020) also stress that the effect depends on the environment, and propose *Maxmin Q-learning*, which takes the minimum over several tables before the maximum, so that the number of tables controls the bias.

Double Q-learning also has less data per table, since each step teaches only one of them. Weng et al. (2020) compare the final mean squared errors and find them equal if double Q-learning uses twice the step size and the average of both tables.

### Off-policy learning with importance sampling

Sometimes we want the value of a policy $\pi$, and the recorded *whole episodes* come from another policy $\mu$. Then we weight each return with the ratio of the probabilities of the episode under both policies,

```math
\rho_{t:T-1}=\prod_{k=t}^{T-1}\frac{\pi(a_k\mid s_k)}{\mu(a_k\mid s_k)}.
```

The probabilities of the world cancel, because they are the same for both, so no model is needed. Chapter 27 derives this and compares the variants with a program. We repeat only what matters for control. The plain estimate, the mean of $\rho G$, is right on average if $\mu(a\mid s)>0$ wherever $\pi(a\mid s)>0$. This condition is called *coverage*. But a product of many ratios is mostly almost zero and sometimes huge, so the noise can be enormous. *Weighted* importance sampling divides by the sum of the weights, which costs a small bias and saves much noise. *Per-decision* importance sampling gives each reward only the ratios of the actions before it, since later actions cannot have influenced it. Coverage concerns states as well as actions. If $\mu$ never reaches a region that $\pi$ would visit, no weight can create the missing data.

One-step Q-learning avoids all this. The same questions return in offline learning (Chapter 30) and in the ratio of PPO (Chapter 29).

## Deep Q-networks

### From tables to networks

A table needs one row per state. The screen of an Atari game has more possible pictures than there are atoms in the universe, and the agent will never see the same picture twice. So a table would never learn anything about the *next* picture. A network $Q_\theta(s,a)$ with parameters $\theta$ can: what it learns about one picture also changes its opinion about similar ones. This is called *generalization*.

For a finite number of actions one uses a small trick. The network receives the state and gives *all* action values at once, one output per action. Then the best action and the maximum in the target cost one forward pass and not one per action.

The learning rule seems obvious. Treat the target as a label and make one step of gradient descent on the squared error:

```math
\theta\leftarrow\theta+\alpha\big[r+\gamma\max_{a'}Q_\theta(s',a')-Q_\theta(s,a)\big]\nabla_\theta Q_\theta(s,a).
```

For a table this is exactly Q-learning. For a network it often fails, for three reasons. *The samples resemble each other.* A hundred consecutive pictures show the same corner of the game. The network adapts to this corner and forgets the others. Stochastic gradient descent assumes samples that are roughly independent. *The label moves.* It is calculated with the same parameters that we are changing. *And the movement is not random:* correcting the value of one state also changes the value of the next, similar state, which stands in the target. If the prediction goes up, the target may go up with it, and the network runs after itself.

### DQN: target networks and replay

The *deep Q-network* (DQN; Mnih et al., 2013 and 2015) learned to play Atari games from pictures with two ideas against these problems.

**Target network.** Keep a second copy of the network, with the parameters $\theta^-$, and use it only for the targets. It receives no gradients. Every $C$ steps the current parameters are copied into it. (In DQN $C$ was 10,000.) With $d=1$ if the task ended at this step and $d=0$ otherwise, the target and the loss are

```math
y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a'),\qquad\mathcal{L}(\theta)=\mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\big[\ell\big(y-Q_\theta(s,a)\big)\big],
```

where $\mathcal D$ is the memory explained below and $\ell$ is the squared error or a similar function. Between two copies the labels do not move, and we have ordinary supervised learning. After the copy the labels are renewed. So one period is approximately one application of the Bellman operator. This view is called *fitted Q iteration*.

It is not enough to stop the gradient at the target and to use the current parameters. Then nobody *differentiates* the label, but it still moves after every step. A softer variant moves the copy a little in each step, $\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$ with a small $\tau$ such as 0.005. This is called *Polyak averaging*. "Target-network time constants" compares the two.

The frozen network has a price. The labels are old, so news travels more slowly.

**Experience replay.** Store each step $(s,a,r,s',d)$ in a large memory. (DQN kept one million.) For each update draw a random batch from it. This does three things. The steps in a batch come from different episodes, so they are nearly unrelated. Each experience is used several times. And the distribution of the training data changes slowly, because it is an average over many past policies. Replay is allowed because Q-learning is off-policy: it does not matter that an older version of the agent chose the actions.

The size of the memory is a compromise. If it is too small, rare events such as an early failure are overwritten, and the network forgets them. If it is too large, most of the data come from a beginner whose situations no longer occur. Zhang and Sutton (2017) report that a memory that is too large can hurt significantly. Fedus et al. (2020) found that the answer depends on the rest of the agent.

**Loss.** TD errors can be large, especially early or after a rare reward. The gradient of the squared error is proportional to the error, so a single surprise can throw the network off course. DQN therefore limited the error in the gradient to the interval from −1 to 1. This is the same as using the **Huber loss**, which is a parabola near zero and a straight line outside:

```math
\ell(\delta)=\begin{cases}\frac12\delta^2&\text{if }\vert\delta\vert\le1,\\ \vert\delta\vert-\frac12&\text{otherwise.}\end{cases}
```

Its slope is $\delta$ inside and $\pm1$ outside. The $-\frac12$ makes the two parts meet at $\delta=1$, where both are $\frac12$.

This is not free of side effects, although it is rarely mentioned. The squared error is smallest at the *mean* of the targets, and the Bellman equation is a statement about means. The absolute error, which the Huber loss resembles for large errors, is smallest at the *median*. *By hand:* a state is followed by a target of 100 in nine of ten cases and by 0 in one case. The mean is 90. With the Huber loss the errors are far outside the parabola, so each sample pulls with the same strength 1. Nine pull up and one pulls down until the prediction is just below 100. The rare failure is almost ignored. Our experiment will show that this can matter.

**Reward clipping.** The scores of different games differ by a factor of a thousand. DQN replaced every reward by its sign, limited to the interval from −1 to 1. So one set of settings worked for all games. The price is a changed task. *By hand:* path A has ten coins worth 1 each, path B one treasure worth 100. With clipping, A looks ten times better than B. Newer agents keep the size and rescale. Pohlen et al. (2018) apply a squashing function to the target and undo it before the next Bellman step. PopArt (Chapter 27) normalizes the targets.

**Architecture and inputs.** The input is a stack of the last four pictures in grey, $84\times84$ points each, because one picture does not show in which direction the ball flies. There are three convolutional layers. The first has 32 filters of size 8 with stride 4 and gives a map of $20\times20$. The second has 64 filters of size 4 with stride 2 and gives $9\times9$. The third has 64 filters of size 3 with stride 1 and gives $7\times7$. These $64\cdot49=3{,}136$ numbers go to a layer with 512 units and then to one output per action, at most 18. In total there are about 1.69 million parameters, of which 1.6 million lie in the layer of 512 units. The network chooses an action only at every fourth picture and repeats it in between. This saves time and makes the effect of an action larger.

**Ends of episodes.** The factor $1-d$ deserves a second look. It must be 0 only if the *task* has ended. If the recording was cut by a time limit, the world would have gone on, and the target needs the value of the last state (Chapter 27). A frequent mistake is a single flag `done` for both. Another is to take the state after the automatic reset as $s'$. For the memory this means: store "terminated", not "done", and store the last state before the reset.

**Update ratio.** DQN makes one gradient step for four steps in the environment. More updates use the data better, up to a point where the network fits its own mistakes. The section "Collapse late in training, plasticity and resets" treats this ratio.

Here is one step of learning on paper. A batch contains two steps, with $\gamma=0.9$. The first has the reward 1, is not terminal, and the frozen network says $(3,5)$ for its next state. The learning network predicts 4.8 for the action taken. The target is $1+0.9\cdot5=5.5$, the error is 0.7, the Huber loss 0.245 and the slope 0.7. The second step has the reward −1 and is terminal, and the prediction was 2. The target is −1, the error is −3, the loss is 2.5 and the slope is limited to −1. The network moves the first prediction up and the second one down, and does not touch the outputs of the other actions directly.

### An honest experiment: which parts does DQN need?

The usual story says: without a target network DQN diverges, without replay it does not learn, double targets improve it. Is this true in a task that everybody can run? We take the most common one. A pole stands on a cart, and the agent pushes the cart left or right 50 times per second. Each step in which the pole stands brings the reward 1. The episode ends when the pole leans by more than 12 degrees or the cart leaves the track, and we cut it after 500 steps. With $\gamma=0.99$ no value can exceed 100.

To make the comparison fair, each version is run with three learning rates and four random seeds. The best rate of *this version* is then used for 12 new seeds, and only these are reported. All versions get 8,000 steps of learning, small networks with two layers of 32 units, and batches of 32. The program trains 120 agents at the same time by giving every tensor a leading axis for the agents. It needs one to three minutes.

```python
# Ten versions of DQN on the balancing pole. Many small networks learn side by side:
# every tensor has one leading axis that counts independent agents.
import math
import torch
torch.set_num_threads(4)
DISCOUNT, LIMIT, SIZE = 0.99, 500, 10_000
SCALE = torch.tensor([2.4, 2.0, 0.21, 2.0])

def pole(s, push_right):
    """One step of 0.02 seconds: position, speed, angle, angular speed."""
    x, v, angle, spin = s.unbind(-1)
    force = torch.where(push_right == 1, 10.0, -10.0)
    cos, sin = angle.cos(), angle.sin()
    part = (force + 0.05 * spin**2 * sin) / 1.1
    turn = (9.8 * sin - cos * part) / (0.5 * (4 / 3 - 0.1 * cos**2 / 1.1))
    move = part - 0.05 * turn * cos / 1.1
    s2 = torch.stack([x + 0.02 * v, v + 0.02 * move,
                      angle + 0.02 * spin, spin + 0.02 * turn], -1)
    fallen = (s2[..., 0].abs() > 2.4) | (s2[..., 2].abs() > 12 * math.pi / 180)
    return s2, fallen

def predict(w, s, norm):
    """Q-values of all agents: s has the shape (agents, batch, 4)."""
    h = s / SCALE
    for layer in range(3):
        h = torch.baddbmm(w[2 * layer + 1], h, w[2 * layer])
        if layer < 2:
            spread, mean = torch.std_mean(h, -1, keepdim=True)
            h = torch.relu(torch.where(norm, (h - mean) / (spread + 1e-5), h))
    return h

def test(w, norm, rng, episodes=5):
    """Greedy episodes: mean number of balanced steps, prediction, discounted return."""
    s = (torch.rand(len(norm), episodes, 4, generator=rng) - 0.5) * 0.1
    guess = predict(w, s, norm).amax(-1).mean(1)
    up = torch.ones(s.shape[:2])
    total, real = torch.zeros_like(up), torch.zeros_like(up)
    for t in range(LIMIT):
        s, fallen = pole(s, predict(w, s, norm).argmax(-1))
        total, real, up = total + up, real + up * DISCOUNT**t, up * (~fallen)
        if up.sum() == 0:
            break
    return torch.stack([total.mean(1), guess, real.mean(1)])

def train(rows, steps=8000, first=1000, hidden=32, batch=32, tests=8, seed=0):
    n, rng = len(rows), torch.Generator().manual_seed(seed)
    rate, period, tau, window, double, length, norm, square = (
        torch.tensor([row[key] for row in rows]) for key in STANDARD)
    norm, each = norm.view(n, 1, 1), torch.arange(n)[:, None]
    w = []
    for a, b in ((4, hidden), (hidden, hidden), (hidden, 2)):
        for shape in ((n, a, b), (n, 1, b)):
            w.append((torch.rand(shape, generator=rng) * 2 - 1) / math.sqrt(a))
    w = [x.requires_grad_() for x in w]
    frozen = [x.detach().clone() for x in w]
    m1, m2 = ([torch.zeros_like(x) for x in frozen] for _ in range(2))
    S, S2 = torch.zeros(SIZE, n, 4), torch.zeros(SIZE, n, 4)
    A = torch.zeros(SIZE, n, dtype=torch.long)
    FALL, LAST = torch.zeros(SIZE, n), torch.zeros(SIZE, n)
    fresh = lambda: (torch.rand(n, 4, generator=rng) - 0.5) * 0.1
    s, age, results = fresh(), torch.zeros(n), []
    for i in range(first + steps):
        # 1. every agent plays one step and stores it
        eps = 1.0 if i < first else max(0.05, 1 - (i - first) / (0.2 * steps))
        with torch.no_grad():
            a = predict(w, s[:, None], norm)[:, 0].argmax(-1)
        guess = torch.randint(2, (n,), generator=rng)
        a = torch.where(torch.rand(n, generator=rng) < eps, guess, a)
        s2, fallen = pole(s, a)
        age += 1
        stop = fallen | (age >= LIMIT)
        j = i % SIZE
        S[j], A[j], S2[j], FALL[j], LAST[j] = s, a, s2, fallen.float(), stop.float()
        s = torch.where(stop[:, None], fresh(), s2)
        age = torch.where(stop, 0.0, age)
        if i < first:
            continue
        # 2. draw a batch from the last `window` steps, build one- or n-step targets
        reach = window.clamp(max=min(i, SIZE) - 3)[:, None]
        back = torch.rand(n, batch, generator=rng) * reach
        k = (j - 2 - back.long()) % SIZE
        total, factor = torch.zeros(n, batch), torch.ones(n, batch)
        going = torch.ones(n, batch, dtype=torch.bool)
        after, fell = S2[k, each], FALL[k, each]
        for step in range(3):
            q = (k + step) % SIZE
            use = going & (step < length[:, None])
            total = total + use * factor                      # the reward is always 1
            factor = torch.where(use, factor * DISCOUNT, factor)
            after = torch.where(use[..., None], S2[q, each], after)
            fell = torch.where(use, FALL[q, each], fell)
            going = use & (LAST[q, each] == 0)
        with torch.no_grad():
            judge = predict(frozen, after, norm)
            select = torch.where(double.view(n, 1, 1), predict(w, after, norm), judge)
            best = judge.gather(-1, select.argmax(-1, keepdim=True))[..., 0]
            target = total + factor * (1 - fell) * best       # no future after a fall
        # 3. one Adam step per agent, on the squared or the Huber loss
        value = predict(w, S[k, each], norm).gather(-1, A[k, each][..., None])[..., 0]
        gap = value - target
        huber = torch.where(gap.abs() < 1, 0.5 * gap**2, gap.abs() - 0.5)
        loss = torch.where(square[:, None], 0.5 * gap**2, huber).mean(1).sum()
        grads = torch.autograd.grad(loss, w)
        t = i - first + 1
        with torch.no_grad():
            size = sum((g**2).sum((1, 2), keepdim=True) for g in grads).sqrt()
            for x, g, u, v, z in zip(w, grads, m1, m2, frozen):
                g = g * (10 / (size + 1e-6)).clamp(max=1)     # limit the gradient
                u.mul_(0.9).add_(0.1 * g)
                v.mul_(0.999).add_(0.001 * g**2)
                x -= rate.view(n, 1, 1) * (u / (1 - 0.9**t)) / (
                    (v / (1 - 0.999**t)).sqrt() + 1e-5)
                # 4. the frozen copy: replaced from time to time or averaged slowly
                copy = (t % period == 0).view(n, 1, 1).float()
                z += torch.where(tau > 0, tau, 0.0).view(n, 1, 1) * (x - z)
                z += copy * (tau == 0).view(n, 1, 1) * (x - z)
        if t % (steps // tests) == 0:
            with torch.no_grad():
                results.append(test(w, norm, rng))
    return torch.stack(results, -1)                           # (3, agents, tests)

STANDARD = dict(rate=0.0, period=100, tau=0.0, window=SIZE, double=False, length=1,
                norm=False, square=False)
VERSIONS = {
    "standard": {},
    "slowly averaged target": dict(tau=0.01),
    "no target network": dict(period=1),
    "no target, squared loss": dict(period=1, square=True),
    "no target, layer norm": dict(period=1, norm=True),
    "squared loss": dict(square=True),
    "memory of 32 steps": dict(window=32),
    "double": dict(double=True),
    "3-step": dict(length=3),
    "3-step, double, layer norm": dict(length=3, double=True, norm=True)}
RATES = (3e-4, 1e-3, 3e-3)

def study(seeds_select=4, seeds_report=12):
    names = list(VERSIONS)
    rows = [STANDARD | VERSIONS[k] | dict(rate=r)
            for k in names for r in RATES for _ in range(seeds_select)]
    score = train(rows, seed=1)[0][:, -4:].mean(1)            # second half of training
    best = score.view(len(names), len(RATES), -1).mean(2).argmax(1)
    rows = [STANDARD | VERSIONS[k] | dict(rate=RATES[b])
            for k, b in zip(names, best) for _ in range(seeds_report)]
    out = train(rows, seed=2).view(3, len(names), seeds_report, -1)
    return names, [RATES[b] for b in best], out

names, chosen, runs = study()
print("%-27s %6s %7s %7s %10s %6s"
      % ("version", "rate", "all", "last 4", "predicted", "real"))
for k, name in enumerate(names):
    steps_up, guess, real = runs[:, k]
    print("%-27s %6g %7.0f %7.0f %10.1f %6.1f"
          % (name, chosen[k], steps_up.mean(), steps_up[:, -4:].mean(),
             guess[:, -1].median(), real[:, -1].mean()))
```

| version | mean steps, all tests | mean steps, second half | predicted value at the end | discounted return at the end |
|---|---:|---:|---:|---:|
| standard (copy every 100 updates, Huber loss, memory of 10,000) | 211 | 207 | 60.5 | 78.7 |
| slowly averaged target ($\tau=0.01$) | 181 | 199 | 57.2 | 82.2 |
| no target network | 9 | 9 | 8,024,061 | 8.9 |
| no target network, squared loss | 167 | 155 | 18,847 | 60.0 |
| no target network, layer norm | 87 | 93 | 117.3 | 47.7 |
| squared loss | 276 | 300 | 68.2 | 91.9 |
| memory of 32 steps | 153 | 156 | 58.0 | 75.9 |
| double | 99 | 141 | 63.0 | 75.4 |
| 3-step | 328 | 334 | 92.5 | 87.0 |
| 3-step, double, layer norm | 388 | 417 | 90.0 | 96.3 |

A greedy test counts how long the pole stands, at most 500 steps. The predicted value is the median over the seeds, the others are means.

*The target network.* Without it, the standard agent fails completely. The values reach eight million where 100 is the maximum. So far the usual story is right. But look at the next line. If we only replace the Huber loss by the squared loss, the agent without a target network learns to balance for about 155 steps, although some of its values are absurd as well. So part of the failure comes from the loss. We can see why. Suppose the network predicts the same number $v$ for every state, and 5 percent of the steps are falls. With the squared loss, $v$ settles at the mean target, $v=1+0.99\cdot0.95v$, which gives 16.8. With the Huber loss and large errors, each step pulls with the strength 1, and the 95 percent without a fall win. They stop only when $v=1+0.99v$, at $v=100$. The rare falls, which are the only information about failure, are outvoted. This calculation explains why the values become too large. It does not explain why they go beyond 100; that is the feedback of the triad, which "The deadly triad as a linear system" treats. Layer normalization alone also keeps the values near the possible range, but the agent learns slowly here.

*Replay.* With a memory of only the last 32 steps the agent is probably somewhat worse and by no means helpless. In this small task the state changes quickly, and 32 steps already contain different situations. In a game with long scenes this would be different. We can say only: here replay helps, but it is not the part on which everything depends.

*Double targets* do not help. With these settings the standard agent does not overestimate. Its predictions are *below* the real returns, 60.5 against 78.7. The reason is simple, and it leads to the most useful number in the table. In 8,000 updates there are 80 copies of the network, and each copy carries the news one step further. An agent that starts near zero can then reach at most $100(1-0.99^{80})=55.2$, plus its small first guess. So the values are too low because there was no time, and a method against values that are too high has nothing to repair. (The double version even scored lower. Part of this may be bad luck in the choice of its learning rate, which rests on four seeds only.)

*Three-step returns* repair just this. Now each copy carries the news three steps, and the limit is $100(1-0.99^{240})=91.0$. The predictions reach 92.5, and the agent balances 334 steps in place of 207.

*The combination* is the best and also the most reliable, as we will see in "Judging a result".

What may we conclude? For this task, this size and this short training: the horizon that the targets can reach mattered most, the shape of the loss mattered more than is usually said, and the double target brought no gain. We may not conclude that double learning is useless or that replay is unimportant for Atari. The value of a component depends on which problem is the bottleneck at the moment. This is the sentence to remember for the interview, and also for one's own work.

### The deadly triad

Function approximation, bootstrapping and off-policy data are each useful, and any two of them together are usually harmless. All three together can make the values grow without limit (Sutton and Barto call this the **deadly triad**).

Why do pairs cause no trouble? *Without off-policy data:* a linear function that is trained by TD on the states that its policy visits converges (Chapter 27). *Without bootstrapping:* if the labels are full recorded returns, the task is ordinary regression, whatever the distribution of the data. *Without function approximation:* a table converges with Q-learning from any data that cover everything.

And together? Bootstrapping brings the network's own errors into the labels. Function approximation spreads each correction to neighbouring states, among them the states in the label. Off-policy data mean that some of these neighbours are never visited, so nobody corrects them. In our experiment the falls were rare in the data, and it is plausible that the values of the states just before a fall were pulled up by all the others; we did not measure this.

DQN has all three ingredients. The target network slows the feedback, and replay smooths the data. Neither removes the cause. The maximum adds a pressure upwards. The sign that something is wrong is easy to read: **values above anything that can be earned**. So calculate the limit $R_{\max}/(1-\gamma)$ once and draw it into the diagram of the predictions.

## Rainbow: the extensions

DQN left several weaknesses open, and within three years each of them had received its own remedy. *Rainbow* (Hessel et al., 2018) put six of them into one agent. The table says which weakness each one addresses and which part of the program it changes. In an interview this is worth more than a list of names, because parts that change different things can be combined freely.

| extension | weakness | what is changed |
|---|---|---|
| double DQN | the maximum is too high | how the target is calculated |
| duelling network | each update teaches one action only | the last layers of the network |
| prioritized replay | most stored steps teach nothing new | how the memory is sampled |
| $n$-step returns | news travels one step per period | how the target is calculated |
| distributional learning | the mean hides the luck, large errors give large gradients | output and loss |
| noisy networks | random trying has no plan | the last layers, and the choice of actions |

### Double DQN

Double Q-learning needs two tables. DQN already has two networks, the learning one with the parameters $\theta$ and the frozen one with $\theta^-$. *Double DQN* (van Hasselt, Guez and Silver, 2016) uses them for the two roles. The learning network selects the action, the frozen network judges it:

```math
y=r+\gamma(1-d)\thinspace Q_{\theta^-}\big(s',\arg\max_{a'}Q_\theta(s',a')\big).
```

*By hand.* The learning network says $(2,5)$ for the next state, the frozen one $(7,3)$. With $r=1$ and $\gamma=0.9$, DQN uses $1+0.9\cdot7=7.3$. Double DQN selects the second action and uses $1+0.9\cdot3=3.7$. It costs one more forward pass through the learning network.

The two networks are relatives, not strangers. The frozen one is an earlier copy of the other. An action that was overestimated 5,000 steps ago is often still overestimated now. So the surplus is smaller but not gone. Right after a copy, both networks are equal, and then the target is exactly that of DQN. In the paper, the median score over 49 games with starts chosen by humans rose from 47.5 to 88.4 percent of human performance.

### Duelling networks

In many situations it hardly matters what we do. If a car is standing at a red light, the choice of the radio station changes nothing. But a Q-network learns each action separately. After one step it knows more about the action that was taken and, at the last layer, nothing about the others.

A *duelling network* (Wang et al., 2016) splits the last layers. One branch gives a single number $V(s)$, the other gives an *advantage* $A(s,a)$ for each action. They are joined by

```math
Q(s,a)=V(s)+A(s,a)-\frac{1}{\vert\mathcal{A}\vert}\sum_{a'}A(s,a').
```

*By hand:* $V=10$ and the advantages $(1,-1,3)$ with the mean 1 give $Q=(10,8,12)$.

Why subtract the mean? Without it we could add 5 to $V$ and subtract 5 from all advantages, and nothing would change. The split would have no meaning, and the two branches could drift. With the mean subtracted, $V(s)$ is always the average of the $Q$ values, and $A$ only describes the differences.

What does the split change in learning? Suppose the two branches are free numbers and we correct one of 18 actions by a gradient step. The branch $V$ receives the full gradient, and this moves all actions. If the corrected action moves by 1.94 units, every other action moves by 0.94 units, about half as much. (The numbers are $2-\frac1{18}$ and $1-\frac1{18}$. Exercise 28.29 derives them.) So one experience teaches something about all actions. This is good if the actions are really similar and a disturbance if they are not. Note that this is a change of the network. The target and the loss remain the same, and the split can be combined with everything else. A recent proposal shares values between the actions even more strongly and without additional parameters (Nagarajan et al., 2026).

### Prioritized replay

In a memory of a million steps, most of them are boring: the prediction is already right, and the gradient is almost zero. *Prioritized replay* (Schaul et al., 2016) draws those steps more often that were surprising when they were last used. The priority of step $i$ is $p_i=\vert\delta_i\vert+\epsilon$, where $\delta_i$ is its latest TD error and the small $\epsilon$ keeps every step in play. The probability to be drawn is

```math
P(i)=\frac{p_i^\omega}{\sum_kp_k^\omega}.
```

With the exponent $\omega=0$ all steps are equal, with $\omega=1$ the probability is proportional to the error. (The paper writes $\alpha$ for this exponent and uses 0.6. We write $\omega$, because $\alpha$ is our step size.)

A biased sample changes what is learned. Steps with great luck or great misfortune are overrepresented, and the network learns *their* mean. So each gradient is multiplied by a weight that corrects for the frequency, $w_i=(N\cdot P(i))^{-\beta}$ with $N$ stored steps. "Prioritized replay and the importance-weight correction" shows that $\beta=1$ corrects exactly. In practice $\beta$ starts at 0.4 and rises to 1 during training.

Four details matter in a program. New steps get the largest priority seen so far, so that each is used at least once. A priority is renewed only when its step is drawn, so most priorities are out of date. The step size must be smaller than without priorities, because the typical gradient is now larger; the paper divided it by 4. And the draw must be fast: a *sum tree* makes drawing and changing cost $O(\log N)$.

```python
# A sum tree draws a leaf with a probability proportional to its weight.
import numpy as np

class SumTree:
    """Leaves hold weights; every inner node holds the sum of its two children."""

    def __init__(self, leaves):
        self.n = 1
        while self.n < leaves:
            self.n *= 2
        self.node = np.zeros(2 * self.n)             # node 1 is the root

    def set(self, leaf, weight):
        i = np.asarray(leaf) + self.n
        self.node[i] = weight
        while i[0] > 1:
            i = np.unique(i // 2)
            self.node[i] = self.node[2 * i] + self.node[2 * i + 1]

    def draw(self, u):
        """The leaves whose intervals contain the positions u."""
        u = np.array(u, float)
        i = np.ones(len(u), int)
        while i[0] < self.n:
            left = self.node[2 * i]
            right = u >= left
            u = np.where(right, u - left, u)
            i = 2 * i + right
        return i - self.n

tree = SumTree(4)
tree.set([0, 1, 2, 3], [1, 3, 2, 4])
u = np.random.default_rng(0).random(100_000) * tree.node[1]
shares = np.bincount(tree.draw(u)) / 1e5
print("sum %.0f, drawn shares %s" % (tree.node[1], shares.round(3)))
tree.set([1], 5)
print("after changing one weight: sum %.0f, u = 6 falls on leaf %d"
      % (tree.node[1], tree.draw([6.0])[0]))
```

The leaves carry the weights $1,3,2,4$, and the root holds the sum 10. To draw, we choose a random position $u$ between 0 and 10 and walk down: go left if $u$ is smaller than the sum of the left half, otherwise subtract this sum and go right. The drawn shares agree with the weights. When the second weight becomes 5, the intervals are $[0,1)$, $[1,6)$, $[6,8)$ and $[8,12)$, and $u=6$ falls on the third leaf (number 2, counted from 0).

**When does it hurt?** If the rewards are noisy, the largest errors come from pure luck. The memory then replays noise. Carrasco-Davis et al. (2025) compare this with an agent in front of a television that shows random pictures, and propose to use an estimate of the *reducible* uncertainty as priority. Strong priorities also make the data less similar to the present behaviour. In the study of van Hasselt et al. (2018), stronger prioritization led to unrealistic values more often, and the weights softened this.

### Multi-step returns

The $n$-step target uses $n$ real rewards and then the frozen network:

```math
y=\sum_{k=0}^{n-1}\gamma^kr_{t+k+1}+\gamma^n\max_{a'}Q_{\theta^-}(s_{t+n},a').
```

It has three advantages. A reward reaches $n$ states at once, so with hard copies the news travels $n$ steps per period and not one. The network's own guess is multiplied by $\gamma^n$ in place of $\gamma$, which weakens the feedback of the triad. And early in training, real rewards are simply better than guesses.

It has two costs. The noise of $n$ rewards is larger than that of one. And the actions in between were chosen by an old, exploring policy, which the formula ignores, as we saw with the lucky robot. The deep methods accept this mistake, because $n$ is small. The usual value is 3.

How bad is the missing correction? Compared with $Q^\ast$, each recorded action that is not optimal lowers the target by its loss, so for $Q$-values near the truth the error is *downwards* on average. The surplus of the maximum goes upwards. The two partly cancel, by accident. Hernandez-Garcia and Sutton (2019) tested the common multi-step targets in a DQN-like agent on the task "mountain car". Longer returns helped every method, and the off-policy correction even harmed some of them. Fedus et al. (2020) found on Atari that the uncorrected $n$-step return was the one component with which an agent profits from a larger memory. With 10 million in place of 1 million steps, Rainbow improved by 28.7 percent in the median and DQN by 0.1 percent. DQN with 3-step returns did profit.

At the end of an episode the sum stops. If the task ended after two steps, the target is $r_{t+1}+\gamma r_{t+2}$, without a guess. If only the recording was cut, it is $r_{t+1}+\gamma r_{t+2}+\gamma^2\max_{a'}Q_{\theta^-}(s_{t+2},a')$. The exponent is the number of rewards that were really used.

### Distributional learning: C51, quantiles and IQN

The bold robot of Chapter 27 always delivers. From a low battery its mean return is 5. But it never gets 5. With probability $1/2$ it breaks down at once and gets −1. With probability $1/4$ it has one good day first and gets $7-0.8=6.2$. With $1/8$ it gets 11.96, and so on. *Distributional* learning describes the whole list and not only its mean.

Let $Z(s,a)$ be the random return. The Bellman equation for random quantities says that both sides have the same distribution:

```math
Z(s,a)\overset{D}{=}R+\gamma Z(S',A').
```

In words: take the distribution of the next return, shrink it by $\gamma$, shift it by the reward, and mix over the possible next states. Chapter 152 shows that, for a fixed policy, this step brings distributions closer together by the factor $\gamma$ if the distance is measured with the Wasserstein distance (how far probability must be moved), and not if it is measured with the KL divergence. With the maximum in place of a fixed policy, only the means are guaranteed to converge.

**C51** (Bellemare, Dabney and Munos, 2017) writes the distribution as probabilities on 51 fixed values. The network gives 51 numbers per action, and a softmax turns them into probabilities $p_j$. The value is the mean, $Q(s,a)=\sum_jp_jz_j$, and the action is chosen by the mean as before.

There is one difficulty. After shrinking and shifting, the values no longer lie on the bins. *By hand,* with bins at $-10,0,10,20,30$: a good day moves the value 10 to $7+0.8\cdot10=15$. There is no bin at 15. So we split the mass between the two neighbours, half to 10 and half to 20. A breakdown gives −1, and its mass goes to −10 with the share 0.1 and to 0 with the share 0.9. This is the **projection**. The shares are chosen so that the mean stays the same: $0.1\cdot(-10)+0.9\cdot0=-1$. The projected distribution is the target, and the network is trained with the cross-entropy between the two, as in classification.

**QR-DQN** (Dabney et al., 2018) turns the idea around. It fixes the probabilities and learns the places. The network gives $N$ numbers per action, each standing for a share $1/N$ of the probability. The $i$-th number should be the *quantile* at the level $\tau_i=(i-\frac12)/N$: a fraction $\tau_i$ of the returns lies below it. No range must be chosen in advance.

How can one learn a quantile from samples? With a loss that punishes both directions differently. Let $\theta$ be the prediction, $z$ a sample and $u=z-\theta$. The **quantile loss** is

```math
\rho_\tau(u)=\tau u\ \text{ if }u\ge0,\qquad\rho_\tau(u)=(1-\tau)\vert u\vert\ \text{ if }u< 0 .
```

For $\tau=0.9$ it is nine times worse to predict too low than too high. So the best prediction lies high. *Exactly how high?* Increase $\theta$ by a tiny amount. All samples above become closer, which saves $\tau$ each. All samples below become farther, which costs $1-\tau$ each. Let $q$ be the share of samples below. At the best place both balance: $\tau(1-q)=(1-\tau)q$, so $q=\tau$. This is the definition of the quantile. For the bold robot with $N=4$ the levels are $0.125,0.375,0.625,0.875$ and the quantiles $-1,-1,6.2,16.57$. In networks the corner of the loss at $u=0$ is rounded by a small parabola (quantile Huber loss). Each predicted quantile is compared with each quantile of the target, which makes $N\times N$ pairs.

**IQN** (Dabney et al., 2018) does not fix the levels. A level $\tau$ is drawn at random and given to the network as an *input*, for example through the numbers $\cos(\pi k\tau)$ for $k=0,\ldots,63$, which are transformed by a layer and multiplied with the features of the state. So one network describes the whole curve of quantiles, and one may take as many levels as one can afford. It also allows cautious behaviour: average only over small $\tau$, which means the bad outcomes, and act on this number.

```python
# The distribution of the bold robot's return from a low battery, calculated in three
# ways: exactly, on fixed bins as in C51, and with quantiles as in QR-DQN.
import torch

def project(prob, bins, reward, factor):
    """Move bins z to reward + factor * z and share each mass between two neighbours.

    prob: (batch, bins); reward and factor (0 at a true end): (batch,)."""
    low, high, width = bins[0], bins[-1], bins[1] - bins[0]
    place = (reward[:, None] + factor[:, None] * bins).clamp(low, high)
    b = (place - low) / width                        # position in units of bins
    down = b.floor().clamp(0, len(bins) - 2)
    up_share = b - down
    down = down.long()
    out = torch.zeros_like(prob)
    out.scatter_add_(1, down, prob * (1 - up_share))
    out.scatter_add_(1, down + 1, prob * up_share)
    return out

def quantile_huber(theta, target, kappa=1.0):
    """theta: (batch, N) predicted quantiles, target: (batch, M) samples."""
    n = theta.shape[1]
    tau = (torch.arange(n, dtype=theta.dtype) + 0.5) / n
    gap = target[:, None, :] - theta[:, :, None]     # (batch, N, M)
    size = gap.abs()
    huber = torch.where(size <= kappa, 0.5 * gap**2, kappa * (size - 0.5 * kappa))
    weight = (tau[None, :, None] - (gap < 0).to(theta.dtype)).abs()
    return (weight * huber / kappa).mean(2).sum(1).mean()

torch.set_num_threads(1)                           # tiny tensors need one thread
torch.set_default_dtype(torch.float64)
bins = torch.tensor([-10.0, 0, 10, 20, 30])
hand = project(torch.tensor([[0.0, 0, 1, 0, 0]] * 2), bins,
               torch.tensor([7.0, -1.0]), torch.tensor([0.8, 0.0]))
print("by hand: 7 + 0.8 * 10 = 15 ->", hand[0].tolist(), " end with -1 ->",
      [round(x, 2) for x in hand[1].tolist()])

k = torch.arange(60)                                 # k good days, then the breakdown
returns = 7 * (1 - 0.8**k) / 0.2 - 0.8**k
chance = 0.5 ** (k + 1.0)
print("exact: mean %.3f, P(return > 20) %.3f"
      % ((chance * returns).sum(), chance[returns > 20].sum()))
reward, factor = torch.tensor([7.0, -1.0]), torch.tensor([0.8, 0.0])
for low, high, count in ((-10, 40, 51), (-10, 40, 6), (0, 40, 51), (-10, 15, 51)):
    z = torch.linspace(low, high, count)
    p = torch.full((1, count), 1.0 / count)
    for _ in range(100):                             # repeat the projected Bellman step
        p = project(p.expand(2, -1), z, reward, factor).mean(0, keepdim=True)
    print("%2d bins on [%3d, %2d]: mean %.3f, P(return > 20) %.3f"
          % (count, low, high, (p @ z).item(), p[0][z > 20].sum()))
for n in (4, 32, 256):
    theta = torch.zeros(n)
    tau = (torch.arange(n) + 0.5) / n
    for _ in range(100):                             # quantiles of the mixture
        value = torch.cat([7 + 0.8 * theta, torch.full((n,), -1.0)]).sort().values
        theta = value[(tau * 2 * n).ceil().long() - 1]
    print("%3d quantiles: mean %.3f, lowest quarter %.2f"
          % (n, theta.mean(), theta[: n // 4].mean()))

torch.manual_seed(0)
sample = returns[torch.multinomial(chance, 4000, replacement=True)][None]
theta = torch.zeros(1, 4, requires_grad=True)
optimizer = torch.optim.Adam([theta], 0.05)
for _ in range(3000):
    loss = quantile_huber(theta, sample, kappa=0.01)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
levels = torch.tensor([0.125, 0.375, 0.625, 0.875])
print("quantile loss finds", theta.detach().numpy().round(2)[0],
      " sample quantiles", sample.quantile(levels).numpy().round(2))
torch.set_default_dtype(torch.float32)
```

| description of the bold robot's return at low battery | mean |
|---|---:|
| exact | 5.000 |
| 51 bins from −10 to 40 | 5.000 |
| only 6 bins from −10 to 40 | 5.000 |
| 51 bins from 0 to 40 (range too short below) | 5.833 |
| 51 bins from −10 to 15 (range too short above) | 4.420 |
| 4 quantiles | 4.040 |
| 32 quantiles | 4.939 |
| 256 quantiles | 4.996 |

Bins keep the mean exactly, even if there are only six of them, *as long as all values fit into the range*. If the range is too short, the mean is wrong. Quantiles need no range, but their average is not the mean. Four quantiles miss the rare long lucky runs, and the error enters again at every Bellman step. So each method has its own trap.

**Why does it help if we act on the mean anyway?** In a table it does not. Lyle, Castro and Bellemare (2019) prove that in many cases with tables and with linear functions, distributional and ordinary learning behave exactly the same. So the gains with networks must come from the interplay with the network. Three explanations are discussed, and none is settled: the network must predict more, which gives richer features; the cross-entropy has bounded gradients, as we will calculate in "Value learning as classification"; and the loss adapts to the noise. For the last point there is some theory. Wang et al. (2023) prove bounds that become much better than the usual ones when the best achievable cost is small.

### Noisy networks

Instead of random actions we can use random *weights*. A noisy layer (Fortunato et al., 2018) has two parameters per weight, a mean $\mu$ and a scale $\sigma$, and the weight that is used is $w=\mu+\sigma\varepsilon$ with fresh random noise $\varepsilon$. Both are learned by gradient descent. The agent acts greedily with respect to the noisy values. If two actions are close, the noise can change their order; if one is far better, it cannot. So the network explores more where it is undecided. As long as one draw of the noise is kept, the exploration is also consistent over several steps.

To save random numbers, the noise of a layer with $p$ inputs and $q$ outputs is built from $p+q$ numbers: $\varepsilon_{ij}=f(\varepsilon_i)f(\varepsilon_j)$ with $f(x)=\mathrm{sgn}(x)\sqrt{\vert x\vert}$. The scale starts at $0.5/\sqrt p$. It is often said that the network then learns to switch the noise off. The paper shows a mixed picture. In the last layer the scale fell in all five games that were examined, in the layer before it rose in three of them. Nothing in the loss says "explore well". The noise is shaped by the wish to fit the targets.

### All parts in one loss

The next program joins double selection, a duelling head, noisy layers, C51 and prioritized replay. It is the core of a Rainbow agent without the image network. We test it where we know the answer: 4,000 days of a robot that acts completely at random. The priority is the square root of the loss of the step, which corresponds to the exponent 0.5.

```python
# One loss with all extensions, tested on the robot, whose exact values are known.
import numpy as np
import torch
from torch import nn
import torch.nn.functional as nnf

class NoisyLinear(nn.Module):
    """Weights w = mu + sigma * noise; both mu and sigma are learned."""

    def __init__(self, inputs, outputs, start=0.5):
        super().__init__()
        limit = inputs ** -0.5
        self.mu = nn.Parameter(torch.empty(outputs, inputs + 1).uniform_(-limit, limit))
        self.sigma = nn.Parameter(torch.full((outputs, inputs + 1), start * limit))
        self.new_noise()

    def new_noise(self):
        squash = lambda x: x.sign() * x.abs().sqrt()
        row, column = (squash(torch.randn(n)) for n in self.mu.shape)
        column[-1] = 1.0                             # the last column is the bias
        self.noise = torch.outer(row, column)

    def forward(self, x):
        w = self.mu + self.sigma * self.noise
        return nnf.linear(x, w[:, :-1], w[:, -1])

class Net(nn.Module):
    """Body, then a duelling noisy head that gives log-probabilities of the bins."""

    def __init__(self, inputs, actions, bins, hidden=32):
        super().__init__()
        self.shape = (actions, bins)
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU())
        self.value = NoisyLinear(hidden, bins)
        self.advantage = NoisyLinear(hidden, actions * bins)

    def forward(self, x):
        h = self.body(x)
        a = self.advantage(h).view(-1, *self.shape)
        logits = self.value(h)[:, None] + a - a.mean(1, keepdim=True)
        return logits.log_softmax(-1)

    def new_noise(self):
        self.value.new_noise()
        self.advantage.new_noise()

def rainbow_loss(net, frozen, batch, bins):
    """Returns one cross-entropy per row; it also serves as the new priority."""
    state, action, total, factor, after = batch
    rows = torch.arange(len(action))
    with torch.no_grad():
        choice = (net(after).exp() @ bins).argmax(1)         # the online net selects
        prob = frozen(after)[rows, choice].exp()             # the frozen net judges
        target = project(prob, bins, total, factor)
    return -(target * net(state)[rows, action]).sum(1)

torch.manual_seed(0)
rng = np.random.default_rng(0)
days, s = [], F
for _ in range(4000):                                # a robot that acts at random
    a = int(rng.integers(2))
    r, s2 = day(s, a, rng)
    days.append((s, a, r, s2))
    s = F if s2 == END else s2
s, a, r, s2 = (torch.tensor(np.array(x)) for x in zip(*days))
one_hot = torch.eye(3)
data = (one_hot[s], a, r.float(), GAMMA * (s2 != END).float(), one_hot[s2])
bins = torch.linspace(-10, 40, 51)
net, frozen = Net(3, 2, 51), Net(3, 2, 51)
frozen.load_state_dict(net.state_dict())
optimizer = torch.optim.Adam(net.parameters(), 1e-3)
tree = SumTree(len(days))
tree.set(np.arange(len(days)), 1.0)
steps = 3000
for step in range(steps):
    position = (np.arange(64) + rng.random(64)) / 64 * tree.node[1]
    pick = tree.draw(position)                       # one draw per equal slice
    chance = tree.node[tree.n + pick] / tree.node[1]
    beta = 0.4 + 0.6 * step / steps
    weight = torch.tensor((len(days) * chance) ** -beta).float()
    net.new_noise()
    frozen.new_noise()
    loss = rainbow_loss(net, frozen, [x[pick] for x in data], bins)
    optimizer.zero_grad()
    (weight / weight.max() * loss).mean().backward()
    optimizer.step()
    tree.set(pick, loss.detach().numpy() ** 0.5 + 1e-3)
    if step % 50 == 49:
        frozen.load_state_dict(net.state_dict())
draws = []
with torch.no_grad():
    for _ in range(200):                             # Q for 200 draws of the noise
        net.new_noise()
        draws.append(net(one_hot[:2]).exp() @ bins)
draws = torch.stack(draws).double()
print("exact  ", exact(0.0).round(2).tolist())
print("learned", draws.mean(0).numpy().round(2).tolist())
print("spread over the noise", draws.std(0).numpy().round(2).tolist())
```

| | full, deliver | full, charge | low, deliver | low, charge |
|---|---:|---:|---:|---:|
| exact | 25 | 20 | 11 | 20 |
| learned | 25.02 | 20.05 | 11.21 | 20.04 |

This is a test and not a triumph; a table would do it faster. But a test of this kind should come before the first Atari game. A sign error in the projection, a missing factor at the end or a wrong axis in the duelling head would show here within seconds. The remaining error of 0.21 is of the size to be expected from the luck in about 500 gambles. Notice also the spread caused by the noise in the weights. It is 0.79 for the rare, uncertain action and 0.03 for the others.

### What the ablations say

The Rainbow paper removed one component at a time and compared the medians over 57 Atari games. Prioritized replay and multi-step returns were the most important: without either of them the median fell strongly, and the full agent was better than either reduced agent in 53 of 57 games. Distributional learning came next. In the first 40 million frames its absence did not show, later the agent without it fell behind. Noisy layers helped in the median, with large gains in some games and small losses in others. The duelling head and the double target made little difference in this combination.

Why does double learning seem useless here? The authors looked into it. The bins of the agent end at 10, and the real discounted returns were often larger. So the values were cut off, and underestimated and not overestimated. The clipping of the range did the work of the double target. This is a good lesson about ablations: they measure what a part adds *to the rest*. Its importance would be different with a wider range.

There are more reasons for caution. All variants used the settings of the full agent. The result holds for Atari with 200 million frames. Obando-Ceron and Castro (2021) repeated the study on small tasks and report new insights, and argue that small tasks can be scientifically useful. "Beyond the Rainbow" (Clark et al., 2024) adds six newer improvements and reports a normalized score of 7.4 (interquartile mean over 60 games) after 12 hours on a desktop computer.

### Memory and many actors

**Hidden information.** A stack of four pictures shows velocities, but not a key that was picked up a minute ago. *DRQN* (Hausknecht and Stone, 2015) replaces a layer after the convolutions by a recurrent one (LSTM). With a replay memory this creates a new problem. We draw a sequence from the middle of an old episode. Which hidden state should the network start with? Starting with zeros is wrong, because the episode was already running. The state that was stored when the sequence was played is also wrong, because an older network produced it. *R2D2* (Kapturowski et al., 2019) combines two remedies: store the old state, and let the network first run over a piece of the sequence without learning (*burn-in*), so that the state can recover. Learning starts after that.

**Many actors.** *Ape-X* (Horgan et al., 2018) separates playing from learning. Many processes play, each with its own amount of exploration, and write into one shared prioritized memory. One learner reads from it. The scores and the speed per hour rose strongly. The price is a very large number of frames.

**Hard exploration.** *Agent57* (Badia et al., 2020) builds on this line. One network describes a whole family of policies, from very curious to purely greedy, and a separate mechanism selects which one should play. It was the first agent above the human reference in all 57 games. It needed nearly 80 billion frames; a later agent reached the same goal with 200 times less experience (Kapturowski et al., 2022).

### Practical engineering

**Invalid actions.** In many tasks some actions are forbidden in some states. Set their values to $-\infty$ before every maximum: when acting, when selecting in the target and when evaluating it. The frozen network has never been corrected for impossible actions, so its values there are arbitrary. One trap: in the last state of an episode, *all* actions may be forbidden. The maximum is then $-\infty$, and multiplied by $1-d=0$ it gives "not a number", which spreads through the whole network in one step. So use the reward alone for ends and do not calculate the maximum there.

**Replay memory.** Storing one million transitions with both a current and a next stack of four grey pictures of $84\times84$ points takes $10^6\cdot2\cdot4\cdot84^2=56{,}448{,}000{,}000$ numbers. That is about 56.45 GB with one byte per number and 225.79 GB with four bytes. But neighbouring stacks share three of four pictures. Store each picture once and build the stacks when they are needed. Then about 7.06 GB are enough with one byte per point. Convert to floating point only after the batch has been moved to the graphics card. Three things must be right: a stack must not reach back into the previous episode; it must not reach over the place where the ring buffer is being overwritten; and the last picture of an episode must be stored, although no action follows it, because the value at a time limit needs it. (Store it as its own entry and add these entries to the budget.)

```python
# A replay memory for pictures: each one is stored once, with n-step targets.
import numpy as np

class PictureMemory:
    """One entry per picture. An episode of T steps has T + 1 entries: the closing
    picture has no action and is needed for the value at a time limit."""

    def __init__(self, size, shape, k=4):
        self.size, self.k, self.count = size, k, 0
        self.picture = np.zeros((size, *shape), np.uint8)
        self.action = np.zeros(size, np.int64)
        self.reward = np.zeros(size, np.float32)
        self.terminal = np.zeros(size, bool)         # this step ended the task
        self.first = np.zeros(size, bool)            # first picture of an episode
        self.closing = np.zeros(size, bool)          # last picture, no action

    def add(self, picture, action=0, reward=0.0, terminal=False, first=False,
            closing=False):
        i = self.count % self.size
        self.picture[i], self.action[i], self.reward[i] = picture, action, reward
        self.terminal[i], self.first[i], self.closing[i] = terminal, first, closing
        self.count += 1

    def stack(self, t):
        """Pictures t-k+1 ... t; what lies before the episode stays black."""
        out = np.zeros((self.k, *self.picture.shape[1:]), np.uint8)
        for back in range(self.k):
            i = (t - back) % self.size
            out[self.k - 1 - back] = self.picture[i]
            if self.first[i]:
                break
        return out

    def sample_times(self, batch, n, rng):
        """Times with an action whose stack and n next entries are still stored."""
        low = max(0, self.count - self.size) + self.k - 1
        t = rng.integers(low, self.count - n, size=4 * batch)
        return t[~self.closing[t % self.size]][:batch]

    def item(self, t, n, gamma):
        """State, action, reward sum, factor of the next value, next state."""
        total, factor, k = 0.0, 1.0, 0
        while k < n and not self.closing[(t + k) % self.size]:
            i = (t + k) % self.size
            total, factor, k = total + factor * self.reward[i], factor * gamma, k + 1
            if self.terminal[i]:
                factor = 0.0
                break
        action = self.action[t % self.size]
        return self.stack(t), action, total, factor, self.stack(t + k)

memory = PictureMemory(size=40, shape=(1, 1))        # pictures with a single pixel
number = 0
for episode in range(12):                            # 5 steps each
    for step in range(6):
        number += 1
        closing = step == 5
        ends = step == 4 and episode % 2 == 0        # even episodes truly end
        memory.add([[number]], step % 3, 0.0 if closing else 1.0, ends, step == 0,
                   closing)
for t in (55, 57, 62, 64):                           # picture number is t + 1
    state, action, total, factor, after = memory.item(t, 3, 0.9)
    print("t = %d: state %s, sum %.2f, factor %.3f, next %s"
          % (t, state.ravel(), total, factor, after.ravel()))
times = memory.sample_times(2000, 3, np.random.default_rng(0))
print("sampled times from %d to %d, %d with a closing picture"
      % (times.min(), times.max(), memory.closing[times % 40].sum()))
```

Look at the four lines printed for single times. Step 55 is the second of its episode, so the stack begins with two black pictures. Step 57 is the last but one before a time limit. The window of three rewards meets the limit after two, so the sum is 1.90 and the value of the closing picture counts with $0.9^2=0.81$. Steps 62 and 64 lead to a true end, and the factor is 0.

**Distributed actors.** Run many copies of the environment and let the network choose the actions for all of them in one pass. Store with each step the version of the policy that produced it. An actor can calculate the first priority itself, and the learner renews it later. Watch two numbers that can change independently: the age of the sampled steps and the number of updates per new step. If the learner is slow, the data are old; if the actors are slow, the learner chews the same data again.

**Reading DQN training curves.** The TD loss does not measure progress. It can rise while the agent becomes better, because it discovers better states and all values must grow. It can fall while the agent becomes worse, when all values collapse to the same number and agree perfectly with each other. Look instead at four curves: the returns of separate test episodes with little or no exploration, the mean predicted value against the discounted return that really followed, the distribution of the TD errors, and the visited states.

### Collapse late in training, plasticity and resets

A frequent complaint in practice: the agent plays well after two hours and badly after four. Several causes look alike from outside, and each leaves a different trace.

*The values run away.* Predictions climb above anything possible. Then the target is the suspect: the triad, the frozen network, the ends. *The memory has become narrow.* A good agent never fails any more, so the examples of failure are overwritten. After some time the network has forgotten what happens at the edge, the values there drift up, and the agent walks to the edge again. The returns then show a rhythm of success and collapse, and a larger memory or a protected share of old data helps. *The network has lost its ability to learn*, which is called **loss of plasticity**. Predictions are in a normal range, but the loss on new data no longer falls. Units that are always zero receive no gradient (*dormant units*; Sokar et al., 2023), weights have grown large, features have become alike. *The optimizer remembers too much.* Adam divides by an average of past squared gradients. When the target network is copied, the loss changes suddenly, and the averages belong to the old problem. Asadi, Fakoor and Sabach (2023) reset them at each copy and report better results with Rainbow.

**Updates per step.** The *update-to-data ratio* (UTD, or *replay ratio*) is the number of gradient steps per step in the environment. DQN makes one update per four steps, so its ratio is 0.25. If experience is expensive, as with real robots, one wants a high ratio. But with many updates on few data, the network fits its own early guesses. Nikishin et al. (2022) call this the *primacy bias* and show that a simple treatment helps: **reset** the last layers or the whole network from time to time and keep the memory. The new network learns quickly from the good data that the old one has collected. D'Oro et al. (2023) raise the ratio by a factor of ten with such resets. Hussing et al. (2024) look for the cause and find an old friend: the values diverge at a high ratio, and limiting the size of the features with a normalization removes much of the problem without any reset. A warning about diagnosis comes from Bu et al. (2026). In their runs of a continuous-control agent with a high ratio, the share of dormant units did not predict which runs would fail, while the early growth of the values did.

A reset is not a repair for an agent that acts in the real world while it learns, because the performance drops sharply each time. Chapter 152 compares several treatments of plasticity in a program.

### Judging a result

Two runs of the same program with different random seeds can differ more than two published methods. So a single curve proves nothing.

**What to report.** Run each method with several seeds. For a benchmark with many games, scores are first *normalized*: $(\text{agent}-\text{random})/(\text{human}-\text{random})$. Then they are combined. The *mean* is ruled by one or two games with gigantic scores. The *median* over the games ignores everything except the one in the middle, so almost half of the games could drop to zero without changing it. The **interquartile mean** (IQM) removes the lowest and the highest quarter of all runs and takes the mean of the rest. *By hand:* the scores $0,1,2,3,4,5,6,99$ have the mean 15, the median 3.5 and the IQM $(2+3+4+5)/4=3.5$. If the 3 becomes 1, the median falls to 3 and the IQM to $(1+2+4+5)/4=3$. With few runs the IQM is less jumpy than the median and less blind than the mean.

**Intervals.** An average of ten runs is itself random. The *bootstrap* estimates by how much. Draw ten runs with replacement from the ten that you have, calculate the IQM, and repeat this a few thousand times. The middle 95 percent of the results form the interval. For several games the drawing is done within each game (*stratified*). Agarwal et al. (2021) recommend these tools and report that conclusions in earlier comparisons change when the uncertainty is considered. They distinguish the uncertainty of the *average* from the variation of *single runs*. Whoever trains only once needs the second. Tanaka and Mahmood (2026) argue that it is often forgotten and propose percentile-based measures.

**A deterministic game can be memorized.** The Atari emulator is deterministic. An agent could learn a fixed sequence of buttons. *Sticky actions* (Machado et al., 2018) prevent this: with probability 0.25 the emulator repeats the previous action and ignores the new one. Always state whether they are used, how many frames were seen, whether a lost life ends the episode, and whether the best or the last network is evaluated. A step of the agent is usually four frames of the emulator, so "200 million frames" are 50 million decisions. The period "32,000" of the target network in the Rainbow paper is also counted in frames and means 8,000 decisions.

**Fair settings.** A new method that was tuned for a week will beat an old one with settings from another paper. Give each method the same number of trials, select on some seeds and report on others. Our experiment above did so.

```python
# How sure are we? Interquartile means with bootstrap intervals for the pole runs.
import numpy as np

def iqm(x):
    """Mean of the middle half of the last axis."""
    x = np.sort(np.asarray(x, float), axis=-1)
    cut = x.shape[-1] // 4
    return x[..., cut:x.shape[-1] - cut].mean(-1)

def interval(x, draws=5000, seed=0):
    """Draw as many runs as we have, with replacement, again and again."""
    pick = np.random.default_rng(seed).integers(len(x), size=(draws, len(x)))
    return np.quantile(iqm(x[pick]), [0.025, 0.975])

assert iqm([0, 1, 2, 3, 4, 5, 6, 99]) == 3.5 and iqm([0, 1, 2, 1, 4, 5, 6, 99]) == 3
final = runs[0, :, :, -4:].mean(-1).numpy()          # one number per run
base = final[names.index("standard")]
rng = np.random.default_rng(1)
print("%-27s %5s %13s %13s %9s %12s" % ("version", "IQM", "95% interval", "single runs",
                                        "beats std", "3 seeds each"))
for name, x in zip(names, final):
    low, high = interval(x)
    beats = (x[:, None] > base).mean() + 0.5 * (x[:, None] == base).mean()
    few = rng.choice(x, (5000, 3)).mean(1) > rng.choice(base, (5000, 3)).mean(1)
    print("%-27s %5.0f %6.0f %6.0f %6.0f %6.0f %9.2f %12.2f"
          % (name, iqm(x), low, high, x.min(), x.max(), beats, few.mean()))
```

The table repeats our experiment on the pole with intervals. The score of a run is the mean of its last four tests. (The program also prints the versions without a target network.)

| version | IQM | 95 percent interval | lowest and highest run | beats a standard run | 3 against 3 runs |
|---|---:|---:|---:|---:|---:|
| standard | 191 | 142 to 261 | 74, 413 | 0.50 | 0.50 |
| slowly averaged target | 190 | 138 to 244 | 95, 388 | 0.47 | 0.46 |
| squared loss | 292 | 244 to 349 | 221, 418 | 0.81 | 0.92 |
| memory of 32 steps | 139 | 128 to 176 | 115, 258 | 0.31 | 0.20 |
| double | 144 | 114 to 169 | 62, 209 | 0.29 | 0.13 |
| 3-step | 344 | 283 to 375 | 200, 499 | 0.85 | 0.96 |
| 3-step, double, layer norm | 412 | 383 to 451 | 342, 500 | 0.97 | 1.00 |

"Beats a standard run" is the share of all pairs in which this version scored higher than the standard one. This *probability of improvement* is easy to explain to others. The last column asks what would have happened with only three seeds: how often would the mean of three runs be higher than the mean of three standard runs? For the memory of 32 steps, a study with three seeds would have declared it the winner in one case out of five, although it is probably worse. For the slowly averaged target the decision would be a coin toss. The standard agent itself ranges from 74 to 413 with the same settings.

### Beyond the max

The maximum in the target is easy because there are few actions. It is a small optimization in every step, and there are three situations in which it becomes a problem.

**Continuous actions.** For a robot arm with seven motors one cannot compare all actions. DDPG, TD3 and SAC learn a second network that proposes a good action (Chapter 30).

**Nearly equal actions.** If two actions have almost the same value, a tiny change of the network flips the decision and with it the targets. *Soft Q-learning* (Haarnoja et al., 2017) uses the smooth maximum

```math
V(s')=\alpha\log\sum_{a'}\exp\big(Q(s',a')/\alpha\big)
```

with a temperature $\alpha$, which here is not the step size. It belongs to a modified goal: reward plus $\alpha$ times the randomness of the policy, measured by its entropy. The best policy is then the softmax of the values. It explores by itself, and it keeps several good solutions alive. "The soft maximum and its bounds" derives this. For the robot with $\alpha=1$, the soft values are 25.02 at full and 20.02 at low battery, only a little above the hard ones, because the choices are clear. *Munchausen* learning (Vieillard, Pietquin and Geist, 2020) adds the scaled logarithm of the policy's own probability to the reward. The authors report that DQN with this small change competes with distributional methods, without distributions, $n$-step returns or priorities.

**Data that cannot be extended.** If no new experience can be collected, the maximum looks for the action with the most flattering error, and nobody ever tests it. Such actions were often never seen in the data. *Conservative Q-learning* lowers the values of unknown actions on purpose (Chapter 30). So overestimation is a nuisance online and a disaster offline.

### When not to use Q-learning

Q-learning is a good choice when the actions are few and discrete, when experience is expensive and can be stored, and when a stream of old or foreign data is available. Games, scheduling, traffic lights, choosing one of twenty offers in a longer dialogue are of this kind.

Look for something else in the following cases. If the simulator is almost free, a policy-gradient method such as PPO (Chapter 29) is simpler to run in parallel and usually easier to tune, although PQN narrows this difference. If the actions are continuous or are combinations of many choices, use an actor. If the best policy must be random, as in games with an opponent or with hidden information, a greedy policy cannot express it. If one decision has no influence on later situations, the problem is a *bandit* (Chapter 31), and bootstrapping only adds an error. If the model is known and small, plan with it (Chapter 27). If a wrong action is dangerous, random exploration is not acceptable at all. And if you have good demonstrations and no reward, begin with imitation (Chapter 30).

## Mechanisms in depth: quantifying the biases of value-based control

The earlier sections named the effects: the surplus of the maximum, the caution of the double estimator, errors that add up, weights that correct a biased replay. In an interview the next question is often "how large is it?" This part calculates each effect in a case small enough for paper, and says which design choice belongs to it. A program at the end checks the results.

### Maximization bias on two actions, and how bootstrapping compounds it

Take a state $s'$ with two actions that are both worth 0. Our two estimates carry independent normal errors $X_1$ and $X_2$ with mean 0 and standard deviation 1. What is the mean of the larger one?

There is a neat way to write a maximum: the middle of two numbers plus half of their distance,

```math
\max(X_1,X_2)=\frac{X_1+X_2}2+\frac{\vert X_1-X_2\vert}2 .
```

The first part has the mean 0. The difference $X_1-X_2$ is normal with variance $1+1=2$. A normal number with standard deviation $s$ has the mean absolute value $s\sqrt{2/\pi}$, so here $\sqrt2\cdot\sqrt{2/\pi}=2/\sqrt\pi$. Half of it is $1/\sqrt\pi\approx0.56$. With errors of standard deviation $\sigma$ everything is multiplied by $\sigma$:

```math
\mathbb E\big[\max_a\hat Q(s',a)\big]=\frac{\sigma}{\sqrt\pi}\approx0.56\thinspace\sigma .
```

So even with two actions the target is too high by more than half of the noise. With ten actions it is $1.54\sigma$.

**And if the actions are not equal?** Let the second be worse by a gap $\Delta$. If $\Delta$ is much larger than $\sigma$, the wrong action almost never wins, and the bias disappears. So the surplus is large exactly where the decision is nearly a tie. This may be one reason why it can grow during training: near a good policy, several actions are often almost equally good.

**The way through time.** Now let every state have such a maximum in its target, with a surplus $b$ per step. The surplus of the next state enters, multiplied by $\gamma$, and a new one is added. If the total settles at $B$, then $B=b+\gamma B$, hence $B=b/(1-\gamma)$. (If the surplus is measured in the values, one factor $\gamma$ more appears; for $\gamma$ near 1 it does not matter.) With $\sigma=1$ and $\gamma=0.99$ a surplus of 0.56 grows to about 56. This is a crude calculation, because the noise shrinks while the agent learns. But it shows why a small surplus per step is a large error over a long horizon.

### Why the double estimator tends to underestimate

Let $\hat Q_A$ and $\hat Q_B$ be independent estimates that are right on average. Table A selects $a^\ast=\arg\max_a\hat Q_A(s',a)$, and we report $\hat Q_B(s',a^\ast)$. Fix the selected action for a moment. Table B knows nothing about the selection, so its error still has the mean 0, and the mean report is the true value of the selected action. Averaging over the selection gives

```math
\mathbb E\big[\hat Q_B(s',a^\ast)\big]=\mathbb E\big[Q(s',a^\ast)\big]\le\max_aQ(s',a).
```

The inequality holds because the true value of any action is at most the largest true value. It is strict as soon as the selection is sometimes wrong. *By hand:* the true values are 0 and −0.3, both with noise of standard deviation 1. Table A prefers the wrong action if a normal number with mean 0.3 and standard deviation $\sqrt2$ is negative. The probability is 0.416. So the mean report is $0.416\cdot(-0.3)=-0.125$. The single estimator reports $+0.43$ on average. The truth is 0.

So the double estimator is too low by "probability of a wrong choice times its cost". This can never be more than the gap itself. It is a mild error, and it goes in the safe direction: an action that is judged too low does not lure the agent. But we have seen with the two doors that "safe" can also mean "never visits the good room".

In Double DQN the frozen network is an older copy of the learning one, so the two are not independent, and part of the surplus remains. TD3 (Chapter 30) takes the smaller value of two critics. This is too low on purpose, because there an actor climbs towards every error that points upwards.

### Error propagation in approximate value iteration

With a network, no step hits its target exactly. Think of training in periods. In period $k$ the targets are calculated from the frozen table $Q_k$, and the regression produces $Q_{k+1}$. This is called **fitted Q iteration**. Suppose that each regression is wrong by at most $\epsilon$ in every entry, $\Vert Q_{k+1}-T^\ast Q_k\Vert_\infty\le\epsilon$, where $\Vert\cdot\Vert_\infty$ is the largest entry in size. How wrong is the final result?

Go from $Q_{k+1}$ to $Q^\ast$ with a stop at $T^\ast Q_k$. The first part of the way is at most $\epsilon$. The second is $\Vert T^\ast Q_k-T^\ast Q^\ast\Vert_\infty\le\gamma\Vert Q_k-Q^\ast\Vert_\infty$, because $Q^\ast=T^\ast Q^\ast$ and $T^\ast$ is a contraction (Chapter 27). So

```math
\Vert Q_{k+1}-Q^\ast\Vert_\infty\le\epsilon+\gamma\Vert Q_k-Q^\ast\Vert_\infty
\quad\Longrightarrow\quad
\limsup_k\Vert Q_k-Q^\ast\Vert_\infty\le\frac{\epsilon}{1-\gamma}.
```

The last step repeats the inequality: $\epsilon+\gamma\epsilon+\gamma^2\epsilon+\cdots=\epsilon/(1-\gamma)$, and the first error is forgotten like $\gamma^k$. (The symbol $\limsup$ stands for the largest value that the sequence comes close to again and again. The sequence itself need not settle.)

**From wrong values to a wrong policy.** Let $Q$ be within $\eta$ of $Q^\ast$ in every entry, and act greedily. In a state where $a$ is chosen although $a^\ast$ is best, we have $Q(s,a)\ge Q(s,a^\ast)$. The true value of $a$ is at least $Q(s,a)-\eta$, and that of $a^\ast$ is at most $Q(s,a^\ast)+\eta$. So one decision costs at most $2\eta$. The mistake can be repeated in every step, and the discounted sum is $2\eta/(1-\gamma)$. With $\eta=\epsilon/(1-\gamma)$ the total loss is at most

```math
\frac{2\epsilon}{(1-\gamma)^2}.
```

(A finer calculation saves another factor $\gamma$.) For $\gamma=0.99$ this is $20{,}000\epsilon$. Such a bound describes the worst case, in which all errors point in the wrong direction. It tells us what to fear: long horizons.

**The largest error is the wrong thing to hope for.** A network minimizes an *average* squared error over the data. Suppose one state has the probability 0.0001 in the memory and an error of 10. It adds only $0.0001\cdot100=0.01$ to the mean squared error, and nobody notices. But the greedy policy looks for large values. If the error points upwards, the policy will walk into this state, and then it is no longer rare. This is what the bound with $\Vert\cdot\Vert_\infty$ hides and what Chapter 27 announced.

Munos (2007) therefore works with average errors. The price is a factor that says how much more often some policy could visit a state than the data do, called a **concentrability coefficient** $C$. *By hand:* if the data visit a state with probability 0.0001 and the greedy policy with 0.2, the ratio is 2,000, and the mean squared error of 0.01 in the data can become $0.01\cdot2{,}000=20$ on the path of the policy. An agent that keeps acting corrects this, because it visits the state and learns the truth. An offline agent cannot, and this is the central problem of Chapter 30.

### The soft maximum and its bounds

The maximum is a rough function. If two actions are worth 1.00 and 0.99, a tiny change flips the decision. *Soft Q-learning* replaces it by a smooth function with a temperature $\alpha>0$,

```math
V_\alpha(s)=\alpha\log\sum_a\exp\big(Q(s,a)/\alpha\big).
```

How far is it from the maximum? Let $m$ be the largest of $K$ values. The sum contains the term $e^{m/\alpha}$, and all others are positive, so the sum is at least $e^{m/\alpha}$. And it has $K$ terms, none larger than $e^{m/\alpha}$, so it is at most $Ke^{m/\alpha}$. Take the logarithm and multiply by $\alpha$:

```math
\max_aQ(s,a)\le V_\alpha(s)\le\max_aQ(s,a)+\alpha\log K .
```

*By hand,* with the values $1,\ 0.9,\ -2$ and $\alpha=0.5$: the terms are $7.389,\ 6.050,\ 0.018$, with the sum 13.457, so $V_\alpha=0.5\ln13.457=1.300$. The bounds are 1 and $1+0.5\ln3=1.549$.

**Where does this formula come from?** Suppose the agent gets, besides the reward, a bonus $\alpha$ times the *entropy* of its policy, $-\alpha\sum_a\pi(a)\log\pi(a)$. The entropy is large if the choice is spread over many actions. We maximize $\sum_a\pi(a)\big(Q(a)-\alpha\log\pi(a)\big)$ under the condition $\sum_a\pi(a)=1$. With a Lagrange multiplier $\lambda$ the derivative with respect to $\pi(a)$ is $Q(a)-\alpha\log\pi(a)-\alpha-\lambda=0$. So $\log\pi(a)=Q(a)/\alpha+$ a constant, which means $\pi(a)\propto\exp(Q(a)/\alpha)$. This is the softmax policy. Insert it with its normalization, $\log\pi(a)=Q(a)/\alpha-\log\sum_b\exp(Q(b)/\alpha)$. The $Q$ terms cancel, and the maximum is $\alpha\log\sum_b\exp(Q(b)/\alpha)=V_\alpha$. So the soft maximum is the exact value of "reward plus entropy".

The derivative of $V_\alpha$ with respect to $Q(s,a)$ is this policy, $\pi(a\mid s)$. Its entries are positive and sum to 1. If all values change by at most $d$, the soft maximum changes by at most $d$. So it is no rougher than the hard maximum in this sense, and the soft Bellman operator is again a contraction with the factor $\gamma$.

Two consequences for practice. The soft value is higher than the hard one by up to $\alpha\log K$ per step, which can add up to $\alpha\log K/(1-\gamma)$. With 18 actions, $\alpha=0.01$ and $\gamma=0.99$ this is already 2.9. So the temperature must fit the size of the rewards. And ties are no longer a problem: two nearly equal actions share the probability, and the targets do not jump when the order changes.

### Prioritized replay and the importance-weight correction

Uniform replay estimates the mean gradient of the $N$ stored transitions, $\frac1N\sum_ig_i$, where $g_i$ is the gradient of transition $i$. Now draw transition $i$ with the probability $P(i)>0$ and multiply its gradient by $w_i=(NP(i))^{-\beta}$. For $\beta=1$ the mean is

```math
\mathbb E_{i\sim P}\big[w_ig_i\big]=\sum_iP(i)\frac{1}{NP(i)}g_i=\frac1N\sum_ig_i .
```

The probability cancels. What we draw twice as often counts half as much. So with $\beta=1$ the priorities change neither the mean update nor its goal. They change the *noise* and the *order* in which things are learned.

*Two transitions by hand.* Let $g_1=10$ and $g_2=0$. The mean is 5. Uniform drawing gives 10 or 0 with probability $1/2$ each, so the variance is 25. Now draw the first with probability 0.9. The weights are $1/(2\cdot0.9)=0.556$ and $1/(2\cdot0.1)=5$. The result is 5.56 or 0, with the mean $0.9\cdot5.56=5$ and the variance $0.9\cdot5.56^2-25=2.8$. The same mean, a ninth of the variance. In general the best probabilities are proportional to the size of the gradient, and the TD error is a cheap stand-in for it.

If the gradients are large because of *noise in the reward*, this no longer helps. The transitions with the greatest bad luck are drawn again and again, and there is nothing to learn from them.

With $\beta< 1$ the correction is incomplete. Transitions with large errors keep more influence, so the solution shifts towards them. This is accepted early in training, when the targets are wrong anyway, and $\beta$ is raised to 1 towards the end.

**A trap in the normalization.** The weights are usually divided by their maximum, so that they only shrink steps. If the maximum is taken over the *whole memory* and kept fixed during the draw, all updates are multiplied by the same constant, and nothing is lost. If it is taken over the *minibatch*, as many programs do, the divisor depends on what was drawn. With a batch of one transition, the normalized weight is always 1, and the correction has vanished. With larger batches the effect is weaker, but the mean is no longer exact.

### The C51 projection preserves the mean inside the support

C51 stores probabilities on fixed values $z_j=V_{\min}+j\Delta z$, called atoms or bins. The target distribution lives at the places $r+\gamma z_j$ (or only at $r$ if the task has ended), which lie between the bins. Let $\hat z$ be such a place, clipped to the interval of the bins, with the mass $p$. If $\hat z$ is exactly a bin, this bin gets all of $p$. Otherwise it lies between the neighbours $z_l$ and $z_u=z_l+\Delta z$, and they share the mass. The closer one gets more:

```math
m_l\mathrel{+}=p\frac{z_u-\hat z}{\Delta z},\qquad m_u\mathrel{+}=p\frac{\hat z-z_l}{\Delta z}.
```

*By hand:* the place 15 between the bins 10 and 20 gives one half to each. The place −1 between −10 and 0 gives 0.1 to −10 and 0.9 to 0.

No mass is lost, because the two shares sum to $(z_u-z_l)/\Delta z=1$. And the mean is kept. The two bins contribute

```math
z_l\frac{z_u-\hat z}{\Delta z}+z_u\frac{\hat z-z_l}{\Delta z}=\frac{\hat z(z_u-z_l)}{\Delta z}=\hat z ,
```

since the products $z_lz_u$ cancel. In the example, $0.1\cdot(-10)+0.9\cdot0=-1$. So for returns inside the interval, C51 learns the same means as ordinary Q-learning, however coarse the bins are. What is lost is sharpness: each projection spreads the distribution a little.

Places outside the interval are clipped, and this *does* change the mean. In the table of the section on distributions, the interval from −10 to 15 lowered the value from 5 to 4.42, and the interval from 0 to 40 raised it to 5.83. A support that is too narrow makes the agent blind to anything better than its upper end. One that is too wide wastes bins. Quantiles avoid the choice, but lose the mean.

One more precision, because it is often said wrongly. The proof of contraction for distributions uses the Wasserstein distance. C51 does not minimize this distance. It minimizes a cross-entropy after a projection, since the Wasserstein distance cannot be minimized without bias from single samples (Bellemare, Dabney and Munos, 2017). The gap between theory and algorithm was one motivation for the quantile method, whose loss *can* be estimated from samples.

### Target-network time constants

How old is a slowly averaged target network? With $\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$, insert the rule into itself. The parameters from $k$ updates ago have the weight $\tau(1-\tau)^k$. The mean age is $\sum_kk\tau(1-\tau)^k=(1-\tau)/\tau$. For $\tau=0.005$ this is 199 updates.

A hard copy every $C$ updates has an age between 0 and $C-1$, on average about $C/2$. So $\tau=0.005$ corresponds in mean age to a copy every 400 updates. The two are still different. The hard copy keeps the target fixed and then jumps. The average moves all the time by a little.

**The price of old targets.** Each Bellman step carries information one state further back. With hard copies, only one such step is made per period. News that must travel over $D$ steps needs $D$ periods. With a reward of 1 per step and $\gamma=0.99$, the value of a state that is worth 100 can reach at most $1+\gamma+\cdots+\gamma^{9}=9.56$ after ten copies (plus the small guess of the first network). In our experiment, 80 copies allowed about 55. So with $\gamma=0.99$ and a period of 10,000 updates, one needs on the order of a million updates before the values can have the right size. $n$-step returns shorten this by the factor $n$.

### A worked debugging question: diverging Q-values

The average predicted value of a DQN agent climbs steadily to 500. The returns of the episodes stay near 20, and the largest possible discounted return is about 30. What do you do?

*First, name what is certain.* A value above the possible range is wrong, whatever the policy is. So this is not slow learning.

*Second, look for a mistake in the target.* If the factor $1-d$ at true ends is missing, the last state is given a future that does not exist. If the target uses the learning network instead of the frozen one, or if the frozen one is copied in every step, the main stabilizer is gone. If the targets are calculated with gradients switched on, a different quantity is minimized. Test the target function alone, with three handmade transitions: one ordinary, one true end, one time limit.

*Third, look at the scale.* Unclipped rewards of size 100 with a squared loss give gradients that throw the network around. Print the largest TD error and the largest gradient norm.

*Fourth, if the code is right,* it is the learning process. Take Double DQN, which removes most of the surplus of the maximum. Lower the number of updates per step, because many updates on the same data feed the network with its own guesses. Try layer normalization. Try longer returns, which rely less on the guess.

*Fifth, find out where the large values are.* List the pairs of state and action with the largest predictions. If these are actions that hardly occur in the memory, the network extrapolates, and we have the deadly triad and not a slip of the pen.

End with measurements that separate the explanations: the values of a fixed set of states over time, the share of targets whose best action is missing in the data nearby, and the correlation between predictions and the discounted returns of fresh episodes. Which numbers would you expect in each case? With a missing end mask, the values near the end of episodes are the most wrong. With extrapolation, the actions that are rare are the most wrong. With surplus from the maximum, the states with many similar actions are the most wrong.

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

The program confirms the calculations of this part: the mean of the larger of two normal numbers by integration, the order "double below truth below single", the bounds of the soft maximum, the two transitions, and the projection including a place outside the bins. The comparison of the two estimators uses 400,000 random draws with a fixed seed (−0.123 and 0.426), and the difference is far larger than its sampling error. The other checks are exact up to rounding.

## Theory in depth: convergence, sample complexity and the deadly triad

This part gives the arguments behind the statements of the earlier sections. Why does Q-learning converge at all, and why can it be so slow? Why does random trying fail exponentially? What does the deadly triad look like as one matrix? What does fitted Q iteration need from the network? And why do recent agents learn values by classification? Each block ends with a program that tests the claims. These programs have names that begin with `t28_` and their own random generators.

### Why tabular Q-learning converges

Write the error of an entry as $e_t(s,a)=Q_t(s,a)-Q^\ast(s,a)$. When the pair is visited, the update pulls the entry towards $(T^\ast Q_t)(s,a)$, plus the luck $w_t$ of this step:

```math
Q_{t+1}(s,a)=(1-\alpha_t)Q_t(s,a)+\alpha_t\big[(T^\ast Q_t)(s,a)+w_t\big],\qquad w_t=r+\gamma\max_{a'}Q_t(s',a')-(T^\ast Q_t)(s,a).
```

All other entries stay as they are. The luck has the mean 0 whatever has happened before, because $T^\ast Q_t$ is exactly the mean of the target. Methods of this kind, which move towards a mean that can only be observed with noise, are called *stochastic approximation*. The word *asynchronous* says that only one entry moves at a time.

**Theorem** (Watkins and Dayan, 1992; Tsitsiklis, 1994; Jaakkola, Jordan and Singh, 1994). Let the table be finite, the rewards bounded and $\gamma< 1$. If every pair is visited infinitely often, and if the steps at the visits of each pair lie between 0 and 1, sum to infinity and have a finite sum of squares, then $Q_t\to Q^\ast$ with probability 1.

*Proof. Part 1: the values stay bounded.* Let all rewards be at most $R_{\max}$ in size, and let $B=R_{\max}/(1-\gamma)$. If all entries are at most $B$ in size, each target is at most $R_{\max}+\gamma B=B$. A mixture of an old value and a target is then at most $B$, too. If the start is larger than $B$, the same argument works with the size of the start in place of $B$. So the noise $w_t$ is bounded, and its variance is at most some number $\sigma^2$.

*Part 2: the noise alone fades.* Look at one pair, and let $W$ start at 0 and follow $W_{n+1}=(1-\alpha_n)W_n+\alpha_nw_n$ at its visits. For $\alpha_n=1/n$ this is simply the average of the noise, and the law of large numbers says that it goes to 0. In general the mean square satisfies $v_{n+1}\le(1-\alpha_n)^2v_n+\alpha_n^2\sigma^2$, since the new noise is uncorrelated with the old. Two things happen. New noise enters with a finite total, $\sigma^2\sum\alpha_n^2$. So after some late visit, all that is still to come is as small as we like. And everything that entered before is multiplied by $\prod(1-\alpha_n)\le\exp(-\sum\alpha_n)=0$. So $v_n\to0$. With a theorem on martingales one obtains also that $W_n\to0$ with probability 1. (We cite this last step.)

*Part 3: the box shrinks.* Suppose that from some time on all errors are at most $D$ in size. We know $D$ exists by part 1. By the contraction, $\vert(T^\ast Q_t)(s,a)-Q^\ast(s,a)\vert\le\gamma D$. Compare the error of one pair with two simpler sequences. $Y$ starts at $D$ and follows $Y\leftarrow(1-\alpha)Y+\alpha\gamma D$. $W$ is the noise sequence of part 2, started anew. Then $\vert e_t(s,a)\vert\le Y_t+\vert W_t\vert$, because this holds at the start, and each update preserves it. Now $Y-\gamma D$ is multiplied by $1-\alpha$ at each visit. The product goes to 0, so $Y$ tends to $\gamma D$. And $W$ tends to 0. So after some time, all errors are at most $\gamma'D$, where $\gamma'$ is any number between $\gamma$ and 1. We have a smaller box. Repeat the argument with $\gamma'D$ in place of $D$. The boxes shrink like $(\gamma')^kD$, and the error goes to 0. $\square$

The proof shows what each assumption is for. "Infinitely often" and the infinite sum bring $Y$ down. The finite sum of squares removes the noise. The contraction makes the next box smaller. It also shows what is *not* used: nothing about how the behaviour is chosen. And it says nothing about the time each box needs. That is the subject of the next section.

**SARSA** needs more, because its target contains the action of a policy that keeps changing. Singh et al. (2000) showed that it converges to $Q^\ast$ if the behaviour is GLIE and the steps satisfy the same conditions. The difference between SARSA's target and that of Q-learning comes only from exploring actions, and these become rarer and rarer.

### Step sizes and sample complexity

The choice $\alpha_n=1/n$ satisfies all conditions, and it turns the target values into plain averages. What can be wrong with an average?

Take the smallest example. There is one state and one action, with reward 1 forever. So $Q^\ast=1/(1-\gamma)$. There is no noise at all. The update is $Q_n=Q_{n-1}+\alpha_n(1+\gamma Q_{n-1}-Q_{n-1})$. Subtract $Q^\ast$ and use $1=(1-\gamma)Q^\ast$:

```math
Q_n-Q^\ast=\big(1-(1-\gamma)\alpha_n\big)(Q_{n-1}-Q^\ast).
```

Each step removes the share $(1-\gamma)\alpha_n$ of the error. With $\alpha_n=1/n$ the remaining share after $N$ steps is $\prod_{n\le N}(1-\frac{1-\gamma}n)$. Its logarithm is about $-(1-\gamma)\sum_{n\le N}\frac1n\approx-(1-\gamma)\ln N$. So the error shrinks like $N^{-(1-\gamma)}$. For $\gamma=0.99$ this is $N^{-0.01}$. To halve the error once, we need $2^{100}$ steps.

The reason is easy to see. An average with $1/n$ gives every target of the past the same weight. The early targets were calculated from a bad table. A table that learns from itself must forget its youth, and $1/n$ forgets nothing. Even-Dar and Mansour (2003) proved that this is general. With *linear* steps $1/n$ the time to converge can be exponential in $1/(1-\gamma)$. With *polynomial* steps $1/n^\omega$, where $\omega$ lies between $1/2$ and 1, it is polynomial.

A better schedule forgets at the right speed. The *rescaled linear* step is $\alpha_n=1/(1+(1-\gamma)n)$. It is almost constant for the first $1/(1-\gamma)$ visits and falls like $1/n$ only later. The remaining share is a product in which neighbours cancel:

```math
\prod_{n=1}^N\Big(1-\frac{1-\gamma}{1+(1-\gamma)n}\Big)=\prod_{n=1}^N\frac{1+(1-\gamma)(n-1)}{1+(1-\gamma)n}=\frac1{1+(1-\gamma)N}.
```

The error now falls like $\frac1{(1-\gamma)N}$.

**How many samples does Q-learning need?** Suppose a simulator gives one sample for each pair in each round. This is the *synchronous* setting. Let $\varepsilon$ be the accuracy wanted in every entry. With good steps, Q-learning needs in the order of

```math
\frac{\vert S\vert\vert A\vert}{(1-\gamma)^4\varepsilon^2}
```

samples up to logarithms, and in the worst case not fewer, as soon as there are at least two actions (Li, Cai, Chen et al., 2021, journal version 2024). Chapter 27 showed that estimating the probabilities and then planning needs one factor $1/(1-\gamma)$ less, and that no method can do better than that. With a single action Q-learning becomes TD learning, and the extra factor disappears. So the loss comes from the maximum: noisy estimates are maximized while they are still noisy, and the surplus travels along the horizon. A variance-reduced form, which keeps a reference table and estimates only the difference to it, reaches the better rate (Wainwright, 2019). In numbers: at $\gamma=0.99$, the factor is 100.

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

| schedule | one state, $\gamma=0.99$, error after 100,000 updates (start: 100) | random problem, $\gamma=0.95$, error after 5,000 rounds |
|---|---:|---:|
| $1/n$ | 88.6 | 6.929 |
| $1/n^{0.7}$ | 35.8 | 1.506 |
| rescaled linear | 0.100 | 0.097 |

The first column fits the formulas. For $1/n$ the finer approximation $100e^{-0.01(\ln N+0.5772)}$ gives 88.61. For the rescaled steps the exact result is $100/(1+0.01\cdot10^5)=0.0999$. The second column has 10 states, 2 actions and noisy rewards, and the order is the same. Deep agents use a constant step with an optimizer such as Adam. It forgets quickly but never comes to rest; Chapter 150 measures how the remaining error depends on the step.

### Exploration needs direction: the combination lock

A lock has $n$ states in a row. In each state one of two actions advances, and the other leads back to the start. The agent does not know which is which. After the right action in the last state the lock opens, and only then is there a reward.

An agent that knows nothing chooses at random. How long does it take? Let $E_k$ be the mean number of steps to reach state $k$ for the first time. To get from state $k$ to $k+1$ we make one step. With probability $1/2$ we have arrived. Otherwise we are back at the start and need $E_{k+1}$ steps again:

```math
E_{k+1}=E_k+1+\tfrac12E_{k+1}\quad\Longrightarrow\quad E_{k+1}=2E_k+2,\qquad E_n=2^{n+1}-2 .
```

*By hand:* $E_1=2$, $E_2=6$, $E_3=14$. Each further state doubles the time. A lock with 30 states needs two billion steps.

Now comes the point. A *greedy* Q-learner with zeros in its table is exactly this random walker. All values are 0 until the first reward, so all actions are ties. Epsilon-greedy and softmax with flat values are the same walker. Nothing that they learn helps, because there is nothing to learn from.

An optimistic table changes the picture completely. Every action that has been tried and gave nothing falls below the untried ones. So a wrong action is tried a few times and then avoided, and the agent sweeps the row in order. A simple count: each of the $n$ wrong actions costs one trial and up to $n$ steps to come back, so the time is of the order $n^2$ and not $2^n$.

This idea has been made precise. E3 (Kearns and Singh, 2002), R-max (Brafman and Tennenholtz, 2002) and MBIE (Strehl and Littman) treat every pair that has not been visited often enough as if it paid the maximal reward. They guarantee, with high probability, nearly optimal behaviour on all but a polynomial number of steps. *Delayed Q-learning* (Strehl et al., 2006) does this without a model. Why does this work? In each step one of two things is true. Either the agent's optimistic plan stays in the known part, and then the plan is as good as it looks, up to small errors. Or it leaves the known part, and then the agent learns something. The second can happen only a limited number of times, because the unknown part is finite. This short argument is called "optimism in the face of uncertainty".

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

| length of the lock | zeros in the table | formula $2^{n+1}-2$ | optimistic table |
|---:|---:|---:|---:|
| 4 | 25 | 30 | 13 |
| 8 | 468 | 510 | 44 |
| 12 | 7,107 | 8,190 | 105 |
| 14 | 33,711 | 32,766 | 130 |

The means are over 20 locks. The optimistic agent needs somewhat more than half of $n^2$ steps, since the values of the early states must be lowered more than once.

When does simple trying suffice? Dann et al. (2022) define a quantity that they call the *myopic exploration gap*. Roughly speaking, it says how much improvement the random trials can discover. The number of samples needed grows with the inverse square of this gap. In a lock we would expect a tiny gap. In a task where each good step is rewarded, the gap is large, and $\epsilon$-greedy is fine.

### The deadly triad as a linear system

Chapter 27 showed how function approximation, bootstrapping and off-policy data together can blow up a single number. What about a network with a million weights? If we look at the *predictions* and not at the weights, the same matrix appears.

Write $x$ for a pair $(s,a)$. For a small change $\Delta$ of the parameters the prediction changes by $\nabla_\theta Q_\theta(x)^\top\Delta$. One mean update of Q-learning, with data that contain the pair $x_j$ with probability $d(x_j)$ and the TD error $\delta_j$, is $\Delta=\alpha\sum_jd(x_j)\nabla Q(x_j)\delta_j$. Insert this:

```math
\Delta Q(x_i)=\alpha\sum_jK(x_i,x_j)\thinspace d(x_j)\thinspace\delta_j,\qquad K(x_i,x_j)=\nabla_\theta Q_\theta(x_i)^\top\nabla_\theta Q_\theta(x_j).
```

The number $K(x_i,x_j)$ says how much a correction at $x_j$ moves the prediction at $x_i$. The matrix $K$ is called the *neural tangent kernel*. For a table it is the identity, because corrections do not spread. For linear features with the matrix $\Phi$ it is $\Phi\Phi^\top$. Let $D$ be the diagonal matrix of the data weights. Then the mean update of all predictions is

```math
Q\leftarrow Q+\alpha KD(T^\ast Q-Q).
```

As long as the greedy policy $\pi$ stays the same, $T^\ast Q=R+\gamma P_\pi Q$, where $P_\pi$ leads from a pair to the next pair. The part that contains $Q$ is $-\alpha KD(I-\gamma P_\pi)Q$. So for small steps the predictions are stable if the eigenvalues of $KD(I-\gamma P_\pi)$ have positive real parts, and they grow without limit if one of them has a negative real part. Every member of the triad has its own letter: function approximation is $K$, off-policy data is $D$, bootstrapping is $\gamma P_\pi$.

*The small example of Chapter 27 in this language.* Two states have the predictions $\theta$ and $2\theta$, the first leads to the second, and all data come from the first. Then $K$ has the rows $(1,2)$ and $(2,4)$, and $D$ has the diagonal $(1,0)$. A correction by one unit in state 1 moves state 2 by two units, and the target of state 1 by $2\gamma$ units. If $2\gamma>1$, the target runs away faster than the prediction follows. The only nonzero eigenvalue is $1-2\gamma$.

**A sufficient condition for stability.** Achiam, Knight and Abbeel (2019) ask when one update brings any two tables closer in the largest entry. Take two tables whose distance is 1, and look at entry $i$ after the update. Its own old value enters with the factor $\vert1-\alpha K_{ii}d_i\vert$. The old values of the others enter with $\alpha\vert K_{ij}\vert d_j$. The targets differ by at most $\gamma$ and enter with $\alpha\vert K_{ij}\vert d_j$ for all $j$. So the new distance is at most

```math
\max_i\Big[\big\vert1-\alpha K_{ii}d_i\big\vert+\alpha\sum_{j\ne i}\vert K_{ij}\vert d_j+\alpha\gamma\sum_j\vert K_{ij}\vert d_j\Big].
```

If the step is small enough that $\alpha K_{ii}d_i\le1$, the bracket is $1-\alpha K_{ii}d_i(1-\gamma)+\alpha(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j$, and this is below 1 exactly if

```math
(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i\qquad\text{for every pair }i .
```

In words: what others do to me must be much smaller than what I do for myself. With $\gamma=0.99$ the factor between the two sides is 199. A table satisfies the condition, because nobody interferes. A network almost never does, and the authors call the condition extremely restrictive. It fails first for pairs with a small $d_i$, the rare ones. In our example, state 2 has $d_2=0$: it receives influence from state 1 and never corrects itself.

So deep Q-learning works outside the guaranteed region. It is not proved to be stable, and it is not doomed either. Van Hasselt et al. (2018) looked for the triad in deep Q-networks on Atari. According to the paper, values that grow without limit were rare. Often they saw *soft divergence*: the values rise far beyond the possible range and come back later. Runs with this behaviour performed worse. Separate target networks, double estimates and longer returns made it rarer, stronger prioritization made it more frequent.

**What the remedies do in this picture.** Target networks replace the question about eigenvalues by the question whether a regression followed by a discount is a contraction (Chapter 27). Che et al. (2024) prove that a target network together with an overparameterized linear model converges under a weaker condition, and that neither of the two is enough by itself. Normalization layers keep the length of the features limited, and with it the entries of $K$. Gallici et al. (2024) prove that regularization such as LayerNorm can make TD converge without a target network and without a replay memory. CrossQ (Bhatt et al., 2024) removes the target network in continuous control with a careful use of batch normalization. $n$-step returns replace $\gamma$ by $\gamma^n$. And data from the present policy change $D$: for a fixed policy with its own visits as weights, the eigenvalues are never negative (Chapter 27).

**The features can also collapse.** Kumar et al. (2021) report that training on the network's own targets again and again lowers the rank of the learned features. Different states then look more and more alike to the last layer, so the entries of $K$ outside the diagonal tend to grow in relation to the diagonal.

The laboratory draws 300 random problems with 10 states, 2 actions and $\gamma=0.95$. Four random features describe the 20 pairs, so corrections must spread. It checks the matrix $\Phi^\top D(I-\gamma P_\pi)\Phi$, which has the same nonzero eigenvalues as $KD(I-\gamma P_\pi)$, once with the visits of the policy itself as weights and once with random weights.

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

With on-policy weights, none of the 300 problems has a negative eigenvalue. With random weights 3 have one. So instability is rare in this family, but when it comes it is violent. On the first bad problem the values reach $8.32\times10^5$ after 5,000 updates and $7.22\times10^{20}$ after 20,000. With the on-policy weights and the same features the method converges, but to values up to 80.4, although no true value can exceed $1/(1-0.95)=20$. Stable does not mean accurate: four features cannot describe 20 values. A penalty on the size of the weights helps only if it is strong enough. With 0.01 the values still explode, with 0.1 they stay below 6.87, and with 1.0 they shrink to 0.42, far below the truth.

### What fitted Q iteration needs from the function class

A common argument goes like this: the network is large enough to represent $Q^\ast$, the memory contains enough data, so fitted Q iteration will find $Q^\ast$. This is wrong. To see why, separate two properties of the set $\mathcal F$ of functions that the network can represent.

**Realizability** means that $Q^\ast$ is in $\mathcal F$. **Bellman completeness** means that for every $f$ in $\mathcal F$ the target function $T^\ast f$ is in $\mathcal F$, too. The method never sees $Q^\ast$. In each period it must fit $T^\ast Q_k$, and if this target is not in the set, the regression makes an error, which enters the next target.

*Smallest example.* Take the two states with the predictions $(\theta,2\theta)$ once more. The rewards are 0, so $Q^\ast=(0,0)$ is in the set, with $\theta=0$. The set is realizable. But the target of $(\theta,2\theta)$ is $(2\gamma\theta,2\gamma\theta)$, two equal numbers, which are not of the form $(\theta,2\theta)$. The set is not complete. And with data from the first state, fitted Q iteration gives $\theta\leftarrow2\gamma\theta$, which explodes for $\gamma>1/2$. More capacity can even destroy completeness: the set that contains only $(0,0)$ is complete, and the larger set of all $(\theta,2\theta)$ is not. When the set contains *all* functions, as a table does, it is complete again.

With completeness and with data that cover what good policies visit, there are guarantees. Their typical form is

```math
\Vert Q^\ast-Q^{\pi_K}\Vert_{1,\rho}\le\frac{2\gamma}{(1-\gamma)^2}\thinspace C^{1/2}\thinspace\max_k\Vert Q_{k+1}-T^\ast Q_k\Vert_{2,\mu}+O(\gamma^K).
```

On the left is the mean loss of the policy after $K$ periods, where the states are weighted with $\rho$, the situations in which we want to be good. On the right is the largest regression error, now as an average over the data distribution $\mu$. The constant $C$ measures how much more often a policy may visit a pair than the data do. The two factors $1/(1-\gamma)$ are those of the simple calculation in "Error propagation in approximate value iteration" (Munos, 2007; Munos and Szepesvári, 2008; the exact constants differ between versions). For a finite set of functions, the regression error falls like $\sqrt{\log\vert\mathcal F\vert/n}$ with $n$ samples.

Can one do without completeness? Not in general. Chen and Jiang (2019) study how necessary such assumptions are. Wang, Foster and Kakade (2020) show for offline data that even if the values of *every* policy are linear in known features, and the data cover all features well, judging a single policy can need a number of samples that is exponential in the horizon.

### Value learning as classification

A network that predicts one number and is trained with a squared error is called a *regression*. Many recent agents do something that looks strange at first. They divide the range of values into bins and let the network predict probabilities of the bins, like a classifier. The value is read off as the mean.

Let the bins have the centres $z_1,\ldots,z_B$. The network gives numbers $\ell_i$ (logits), softmax turns them into probabilities $q_i$, and the prediction is $\hat Q=\sum_iq_iz_i$. A target $y$ is a single number. It must become a histogram $p$ as well. *Two-hot* coding puts mass on the two neighbours of $y$, like the C51 projection. **HL-Gauss** (Imani and White, 2018) draws a normal curve around $y$ and gives each bin the area above it:

```math
p_i(y)=F\Big(\frac{e_i-y}\sigma\Big)-F\Big(\frac{e_{i-1}-y}\sigma\Big),
```

where $e_{i-1}$ and $e_i$ are the edges of bin $i$, $F$ is the distribution function of the standard normal, and $\sigma$ is about three quarters of the width of a bin. The loss is the cross-entropy $-\sum_ip_i(y)\log q_i$. Note the difference to C51. There the histogram describes the *luck* of the return. Here it is only a way to write one number.

**Why should this help?** Three properties can be calculated.

*It still learns the mean.* If one input has many different targets, the cross-entropy is smallest when $q$ is the average of their histograms. Each histogram has the mean $y$ (as long as $y$ is not too close to the ends of the range), so the average histogram has the average target as its mean.

*The gradient is bounded.* The derivative of the loss with respect to $\ell_i$ is $q_i-p_i$. Both are probabilities, so the sizes of all derivatives together are at most 2. For the squared error the derivative is $2(\hat Q-y)$. A target that is wrong by 100 pushes a hundred times harder than one that is wrong by 1. In reinforcement learning such targets are common: they are noisy, they come from an unfinished network, and their size changes.

*Neighbours learn together.* The normal curve covers several bins. So the network is told that 4.9 and 5.1 are similar, which a plain classifier does not know.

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

With 51 bins from −10 to 10, the mean of a coded target differs from the target by at most $1.9\times10^{-6}$ in the inner part. A target of 25 is first clipped to 10 and then read back as 9.73, because half of the normal curve lies outside the range. For the targets 1, 5 and 9 and a prediction near 0, the derivative of the squared error grows from 2.04 to 18.04. The derivatives of the cross-entropy sum to 1.80 to 1.83 in all three cases. And for 2,000 targets with heavy tails, the best histogram has the mean 1.9812, exactly the mean of the targets.

Farebrother et al. (2024) replaced regression by such a classification and report better performance and better use of large networks on Atari, in robotic manipulation, in chess without search and in a word game with a language agent. Their analysis attributes the gain mainly to noisy targets and to targets that change over time. It is not a law. Tarasov, Brilliantov and Kharlapenko (2024) tested the replacement in offline learning. Some algorithms gained on some tasks, and others lost dramatically. The practical price is the range: it must be chosen in advance, and rewards must be scaled so that all values fit into it.

The bins need not have equal width. If values may be 1 or 10,000, one uses narrow bins near zero and wide ones far away, and the two-hot coding between unequal neighbours still keeps the mean. This is better than squashing the target itself, for example with a logarithm. *By hand:* the targets 0 and 100 have the mean 50. The logarithms of $1+y$ are 0 and 4.615, with the mean 2.308, and undoing the logarithm gives only $e^{2.308}-1=9.05$. A histogram with half of its mass at 0 and half at 100 has the right mean 50.

### Scaling value-based deep RL, 2023–2026

In supervised learning a larger network is usually a better one. In value-based reinforcement learning the opposite was seen for years: larger networks and more updates per step often made the agent worse. The last sections offer a reason. More capacity and more updates mean more fitting to the network's own guesses. Since 2023 several groups have reported ways around this. The common element is that the *size of features, gradients or targets is controlled*, and not that a new objective was found.

**Larger networks.** BBF (Schwarzer et al., 2023) reaches superhuman scores on the benchmark Atari 100K, which allows about two hours of play, with a scaled-up value network and a set of supporting choices. Obando-Ceron et al. (2024) put mixture-of-experts layers into value networks, after which more parameters helped. In another work the same group removed most of the weights during training and also reported large gains, so the number of parameters is not the point in itself. SimBa (Lee et al., 2024) combines normalized inputs, a residual path and LayerNorm. SimbaV2 (Lee et al., 2025) keeps weights and features on a sphere and adds a distributional critic with scaled rewards. BRO (Nauman et al., 2024) scales the critic of a continuous-control agent with strong regularization. Wang et al. (2025) go up to 1,024 layers in goal-reaching tasks without rewards.

**Is it predictable?** Rybkin et al. (2025) report that data and compute needed for a given performance lie on a smooth curve that is controlled by the number of updates per step, and that it can be estimated from small runs. Fu et al. (2025) describe *TD-overfitting*: larger batches quickly harm the accuracy of small value networks, but not of large ones.

**Fewer parts.** PQN (Gallici et al., 2024) drops memory and target network, uses LayerNorm and many parallel environments, and is reported to be up to 50 times faster than traditional DQN. Its encoder has been improved since: Hadamax (Kooi et al., 2025) reports a gain of 80 percent over plain PQN on Atari by a change of the image network alone. Palenicek et al. (2026) examine why batch normalization failed in value learning for discrete actions. They report that the choice between running and batch statistics in particular forward passes decides, and that with the right choice it beats LayerNorm in their tests.

**Do we need the target network?** This old question is discussed intensely. Vincent et al. (2025) copy only the last layer and share the rest, which saves memory and closes much of the gap between methods with and without a target network. Weissmann et al. (2026) analyse tabular Q-learning with a target that is frozen for some time. They show how the best period follows from bias and variance, and that a constant period is slightly wasteful compared with one that adapts; a later work extends this to data from one long run. Ramaswamy and Linder (2026) report that dropping the target network after some initial training does not hurt the final policy and lowers the variance. Our own experiment tests the other extreme, no target network from the beginning.

**Overestimation, again.** Nagarajan, White and Machado (2025) train two complete Q-functions with the rule of double Q-learning, instead of reusing the target network. They report that overestimation persists in Double DQN, is lower in their version, and that the aggregate score over 57 Atari games rises. In the theory, Lee (2026) derives separate bounds for errors above and below the truth, in which the errors above may fade more slowly.

**Values for language models.** Wang et al. (2026) train a language model with a Bellman-type value loss and a replay memory instead of a method that uses each batch once, and report faster convergence and a better final result than GRPO on mathematical tasks. Shan et al. (2026) let a critic write a chain of thought before it states a value. Whether replay and values will replace on-policy methods there is open.

All of this is empirical and comes from the authors of the methods. We read the abstracts and repeated none of the experiments. Many works of 2026 are preprints without review. No theory yet predicts when a larger value network helps.

## Implementation laboratory

This program collects three classics: the cliff, the maximum over noisy estimates, and a compact Double DQN. The last one learns on a row of ten places. The agent starts in the middle and walks left or right. The right end pays 1, the left end pays 0.01 as a small temptation, and both end the episode. With $\gamma=0.95$ the value of a place is 0.95 to the power of the number of steps before the last one. So we can compare the network with the exact answer.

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

**The cliff.** Over the last 100 episodes SARSA earns −24.6 per episode, Q-learning −52.5. The greedy path of Q-learning runs in row 2, directly at the edge. SARSA's path goes up to row 0, the farthest from it. The best possible path costs 13. So Q-learning has found the better *plan* and earned less *while learning*, as promised.

**The maximum.** Ten estimates with the true value 0 and standard deviation 1 give a largest value of 1.54 on average, and the double estimator gives 0.000.

**The network.** The learned values agree with the exact ones to about 0.001. Look at the three lines that matter: the online network selects (`a_star`), the frozen network evaluates (`gather`), and the factor `1 - D` removes the future at the ends. The time limit of 50 steps in this program is handled correctly without special code: the loop simply stops, and the flag `done` stays false.

### Build a replay target at the end of an episode

The end of an episode is where most programs are wrong, so we go through one case slowly. A memory for three-step returns has seen the rewards 1 and 2, and then a time limit interrupts a task that would have continued. The discount is 0.9.

The first item starts at the first of the two steps. It can sum only two rewards, $1+0.9\cdot2=2.8$. Then it needs the value of the last observation, multiplied by $0.9^2=0.81$, because two rewards were used and not three. The second item has only the reward 2, and the factor is 0.9. If the end had been a true one, the sums would be the same and both factors would be 0. In no case may a reward of the *next* episode enter.

Now the value with Double DQN. At the last observation the learning network says $(2,5,99)$ and the frozen one $(7,3,200)$. The third action is forbidden there. The learning network chooses among the first two and takes the second, with the value 5. The frozen network gives it the value 3. So the first target is $2.8+0.81\cdot3=5.23$. Taking the frozen network's own maximum would use 7 and give 8.47. Forgetting the mask would use 200. And reading the observation after the reset would evaluate a state that has nothing to do with this episode.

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

**How to draw a prioritized replay item.** Interviewers like this small calculation. The weights are $1,3,2,4$. Their sum is 10. The leaves own the intervals $[0,1)$, $[1,4)$, $[4,6)$ and $[6,10)$. Draw $u$ uniformly between 0 and 10. For $u=6$: the left half of the tree has the sum 4, and 6 is not smaller, so we go right with $u=6-4=2$. There the left leaf has the weight 2, and 2 is not smaller, so we go right again and reach the fourth leaf. Both a draw and a change of a weight walk along one path of the tree, so they cost about $\log_2N$ steps. For a million items that is 20. Do not confuse this with *reservoir sampling*, which keeps a uniform sample of a stream. The tree draws from the items that are still stored, in proportion to their present weights.

### Check the small calculations of this chapter

```python
# The small hand calculations of this chapter.
from math import exp, log, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

# Tabular control: one step, softmax, double Q-learning.
assert near([7 + 0.8 * 8, 20 + 0.1 * (13.4 - 20), 7 + 0.8 * 15], [13.4, 19.34, 19])
assert near([exp(7 / 5), 4.06 / 5.06, 1 / (1 + exp(-7))], [4.06, 0.80, 0.999])
assert near([1 + 0.9 * 8, 1 + 0.9 * 4, sqrt(2 * log(10))], [8.2, 4.6, 2.15])
# DQN: layers, one batch on paper, means and medians.
layers = [32 * (64 * 4 + 1), 64 * (16 * 32 + 1), 64 * (9 * 64 + 1),
          512 * (3136 + 1), 18 * (512 + 1)]
assert near([sum(layers), layers[3]], [1.69e6, 1.6e6])
assert [(84 - 8) // 4 + 1, (20 - 4) // 2 + 1, 9 - 3 + 1] == [20, 9, 7]
assert near([0.5 * 0.7**2, 3 - 0.5, 1 / (1 - 0.99 * 0.95)], [0.245, 2.5, 16.8])
assert near([100 * (1 - 0.99**80), 100 * (1 - 0.99**240)], [55.2, 91.0])
# Extensions: duelling, return of the bold robot, memory.
advantage = np.array([1, -1, 3])
assert near(10 + advantage - advantage.mean(), [10, 8, 12])
assert near([7 - 0.8, 7 + 5.6 - 0.64], [6.2, 11.96])
assert near([1e6 * 8 * 84**2 / 1e9, 4e6 * 8 * 84**2 / 1e9, 84**2 / 1e3],
            [56.45, 225.79, 7.06])
# Mechanisms: surplus, wrong choice, bounds, soft maximum, target age.
assert near([0.5642 / 0.01, 2 / 0.01**2, 0.01 * 2000], [56, 20000, 20], 0.01)
soft = [exp(2), exp(1.8), exp(-4)]
assert near([*soft, sum(soft), 0.5 * log(sum(soft)), 1 + 0.5 * log(3)],
            [7.389, 6.050, 0.0183, 13.457, 1.300, 1.549])
assert near([log(18), 0.9 * 5.5556**2 - 25, 0.995 / 0.005], [2.89, 2.778, 199])
values = np.zeros(2)                         # soft values of the robot, alpha = 1
for _ in range(300):
    q = np.array([[7 + 0.4 * values.sum(), 0.8 * values[0]],
                  [3 + 0.4 * values[1], 0.8 * values[0]]])
    values = np.log(np.exp(q).sum(1))
assert near(values, [25.02, 20.02], 1e-3)
# Theory: slow steps, eigenvalue of the two-state example, wrong days.
assert near([100 * exp(-0.01 * (log(1e5) + 0.5772)), 100 / 1001], [88.61, 0.0999])
K, D = np.array([[1, 2], [2, 4.0]]), np.diag([1.0, 0])
chain = np.array([[0, 1], [0, 1.0]])
assert near(np.linalg.eigvals(K @ D @ (np.eye(2) - 0.9 * chain)).real.min(), 1 - 1.8)
assert near([0.9 * (0.8 + 0.64), 11**7 / 1e6], [1.3, 19.5])
assert near([log(101), log(101) / 2, exp(log(101) / 2) - 1], [4.615, 2.308, 9.05])
# Exercises.
p = np.array([2, 1, 0.1]) ** 0.6
w = p.sum() / (3 * p)
assert near([*p / p.sum(), *w, *w / w.max()],
            [0.548, 0.361, 0.091, 0.608, 0.923, 3.67, 0.166, 0.251, 1])
assert near([1 / (1 + exp(-1)), 1 / (1 + exp(-10))], [0.731, 0.99995])
assert near([0.36 * 5 + 0.64 * 10, 0.6 * 7 + 0.4 * 12, 9 / 11], [8.2, 9, 0.82])
assert near([1 + 0.5 * log(2), 2 - 1 / 18, 1 - 1 / 18], [1.347, 1.94, 0.94])
assert near([log(0.1) / log(0.99), 230 / 3, 1 / 0.28], [229.1, 77, 3.57])
assert near([0.4 / 1.2, 0.04 / 1.02], [1 / 3, 0.039], 0.01)
print("all small calculations of this chapter: passed")
```

## Interview questions with model answers

**"SARSA versus Q-learning?"** Both correct one entry of the table after each step. SARSA uses the value of the action that is really taken next. So it learns the values of the behaviour, including its random experiments, and is on-policy. Q-learning uses the largest value of the next state. So it learns the values of the greedy policy while another policy collects the data, and is off-policy. On the cliff, SARSA takes the safe path and earns more during learning; Q-learning finds the shortest path along the edge. Q-learning converges in a table if every pair is visited again and again and the step sizes fall suitably.

**"Why does Q-learning overestimate, and how does Double Q-learning help?"** The largest of several noisy estimates is on average larger than the largest true value (Jensen's inequality). The target contains this maximum, so the surplus is passed on from state to state. Double Q-learning selects the action with one estimate and evaluates it with another, whose errors are independent. The luck that made the action look best is then not counted a second time. The price is a slight underestimation.

**"Why does DQN need a target network and replay?"** The target network keeps the labels fixed for a while. Otherwise each step would also move the label, and the network would run after itself. Replay mixes steps from many episodes, so the samples of a batch are nearly unrelated, and it uses each experience several times. Without them one sees values that grow beyond every possible return, or a network that forgets old situations. Good candidates add that the need depends on the setting: layer normalization, other losses and many parallel environments can replace the target network.

**"What is the deadly triad?"** Bootstrapping, function approximation and off-policy data. The network's own errors enter the labels, corrections spread to neighbouring states, and the states that would need a correction do not occur in the data. Then values can grow without limit. Any two of the three are much less dangerous.

**"What do dueling networks and prioritized replay change?"** The duelling network changes the architecture. It learns one value for the state and the differences between the actions, so each step teaches something about all actions. Prioritized replay changes the sampling. Steps with a large TD error are drawn more often, and weights correct the mean update. Neither changes the target.

**"The TD loss is going up. Is training failing?"** Not necessarily. If the agent reaches better states, the values and with them the errors grow. Judge the progress by separate test episodes and compare the predictions with the discounted returns that really followed. If predictions exceed the largest possible return, then something is wrong.

**"Explain how neural networks are used in DQN. How do target networks and replay stabilize training, and what fails without them?"** *(Reported: Amazon, data scientist, PracHub, 2025, in our wording.)* The network maps a state to the values of all actions and is trained like a regression, with labels from the Bellman equation. Then give the two reasons above, and name one concrete failure for each. Without the frozen copy: runaway values. Without replay: a batch of neighbouring frames, a network that adapts to the present scene and forgets the others. In contrast, a policy-gradient method learns the probabilities of actions directly, and an actor-critic method learns both.

**"When should a transition stop bootstrapping?"** *(Listed on PracHub, 2026, without a company, in our wording.)* Only if the task itself has ended. At a time limit the target needs the value of the last state before the reset. So the memory must store "terminated" and not a common flag for both cases. With $n$-step targets the exponent of $\gamma$ is the number of rewards that were really summed.

**"Does off-policy Q-learning always converge?"** *(Listed on PracHub, 2026, without a company, in our wording.)* In a finite table yes, if all pairs are visited infinitely often and the steps fulfil the two conditions on their sums. With function approximation no; there are examples with two states in which the values explode. And even in the table, convergence can be too slow to be useful, for example with the step size $1/n$ and a discount near 1.

**"How do you choose $\epsilon$, and when is $\epsilon$-greedy not enough?"** Start with much exploration, reduce it to a small constant such as 0.05 or 0.01 over a fixed share of the training, and test without it. It is not enough if a reward needs a long sequence of right actions. In a lock with two actions and $n$ places, random trying needs about $2^{n+1}$ steps. Then use optimism, bonuses for novelty, several value functions, demonstrations or a better reward.

## Hard interview questions with worked answers

Value-based learning is a favourite topic for questions about depth. The standard explanations are easy to learn by heart, so interviewers ask for sizes and conditions: how large is the overestimation, what exactly does the weight correct, when is there a guarantee? Try each question on paper first.

**Q1 (stats). "Quantify the overestimation bias of the max operator, and show that the double estimator removes it."** Let ten actions all have the true value 0, with independent errors from $\mathcal N(0,1)$. The mean of the largest estimate is that of the largest of ten standard normal numbers, 1.54. The true maximum is 0. In general, for any fixed action $b$ we have $\max_a\hat Q(a)\ge\hat Q(b)$. Take means and choose the best $b$; this gives Jensen's inequality for the maximum. The gap grows with the noise and slowly with the number of actions. In Q-learning it enters every target and adds up to about $b/(1-\gamma)$ for a surplus $b$ per step.

The double estimator reports $\hat Q_B(\arg\max_a\hat Q_A(a))$. For a fixed selected action, the error of B has the mean 0, because B did not take part in the selection. So the mean is the true value of the selected action. In this example all actions are equal, and the result is exactly right on average. In general the selected action is sometimes not the best one, and the result is slightly too low. In Double DQN the two networks are related, so the surplus becomes smaller but does not vanish.

**Q2 (math). "Under what conditions does tabular Q-learning converge to $`Q^\ast`$?"** Watkins and Dayan (1992) proved convergence with probability 1 for finite tables, bounded rewards and $\gamma< 1$, if every pair is visited infinitely often and the steps of each pair satisfy $\sum_t\alpha_t=\infty$ and $\sum_t\alpha_t^2< \infty$. The behaviour can be any policy that visits everything. The idea of the proof: the mean update points to $T^\ast Q$, and $T^\ast$ brings tables closer together. The infinite sum removes the start, the finite sum of squares removes the noise, and the error passes through smaller and smaller boxes. With a constant step the values keep moving in a neighbourhood of $Q^\ast$. For the *behaviour* to become optimal as well, the exploration must fade, but slowly enough (GLIE). With function approximation the statement is no longer true in general (Q4).

**Q3 (depth). "Why does prioritized experience replay need importance-sampling weights?"** The update is a mean over the memory. If surprising steps are drawn more often, it becomes a different mean, and the network settles at a different place: it learns what is typical for *surprising* steps. The weight $1/(NP(i))$ cancels the frequency exactly. With the exponent $\beta< 1$ the correction is partial. Schaul et al. (2016) let $\beta$ rise from about 0.4 to 1, because an exact mean matters little while the targets are still wrong. Two follow-ups are common. First, dividing by the largest weight of the *memory* only rescales the step, while dividing by the largest weight of the *minibatch* changes the mean again; with a batch of one, the weight is always 1. Second, with noisy rewards the largest errors are luck, and prioritization then replays noise, even with correct weights.

**Q4 (math). "Give an example where off-policy TD with linear function approximation diverges."** Two states have the predictions $w$ and $2w$. The first leads to the second, all rewards are 0, and only this step is in the data. The update is $w\leftarrow w+\alpha(\gamma2w-w)=w(1+\alpha(2\gamma-1))$. For $\gamma>\frac12$ the factor is larger than 1, and $w$ explodes, although $w=0$ would be exactly right. The update raises the first prediction by one unit and its own label by $2\gamma$ units. Baird's example does the same with seven states and equal visits to all of them. The remedies are on-policy data, which would also update the second state; methods that follow the gradient of the projected Bellman error with a second set of weights (GTD2, TDC); a strong penalty on the weights together with a target network; or longer returns.

**Q5 (depth). "Which components of Rainbow matter most?"** In the ablation over 57 Atari games, removing prioritized replay or multi-step returns cost the most in the median. Distributional learning came next and mattered only after about 40 million frames. Noisy layers helped in the median with exceptions. The duelling head and the double target made little difference. Then show that you can read an ablation. The double target looked useless because the range of the bins ended at 10 and cut the values off, so there was no overestimation left to repair. An ablation measures the contribution to the rest of *this* agent in *this* benchmark. In our small experiment, longer returns helped most as well, and the likely reason was that the news travels only one step per copy of the target network.

**Q6 (depth). "What is distributional RL, and why might it help even if you act on the mean?"** It learns the distribution of the return $Z(s,a)$ from the equation $Z(s,a)\overset{D}{=}R+\gamma Z(S',A')$. C51 learns probabilities on 51 fixed values. After shrinking and shifting, the target no longer lies on these values and is projected onto them, in a way that keeps the mean; the loss is a cross-entropy. QR-DQN fixes the probabilities and learns the values with the quantile loss. IQN receives the level as an input. Acting on the mean, a table would gain nothing. With networks, richer targets may give better features, and the cross-entropy has bounded gradients. Which reason is the main one is not settled. The distribution itself is useful for cautious behaviour. A frequent slip: the equation is a contraction in the Wasserstein distance for a *fixed* policy. It is not one in the KL divergence, and with the maximum it is not one in any distance between distributions. The projection is needed for a simpler reason: the shifted values do not lie on the bins. As a side note, Dabney et al. (2020) reported that the firing of dopamine cells in mice fits a distributional code.

**Q7 (debugging). "Your DQN agent learns well and then performance collapses late in training. What do you check?"** Sort the causes by their traces. If the predictions climb above $R_{\max}/(1-\gamma)$, the values diverge: check ends, target network, step size. If the predictions are normal and performance swings up and down, look at the memory: a good agent stops producing failures, forgets them and then fails again. Try a larger memory or keep a share of old data. If the loss on *new* data no longer falls, the network has lost plasticity: look at units that are always zero, at the norms of the weights and the rank of the features, and test a reset of the last layers while keeping the memory. If the collapse comes right after copies of the target network, look at the optimizer, whose averages belong to the old loss. Also check the evaluation itself: exploration switched off or not, the same version of the environment, enough episodes. Then change one thing at a time and use several seeds, because one collapse in one run proves nothing.

**Q8 (breadth). "Why can't you use DQN directly for continuous actions?"** Both acting and the target need $\max_aQ(s,a)$. With 18 actions this is a comparison of 18 numbers. With a continuous action it is an optimization problem in every step and for every sample of a batch. A grid with $k$ values for each of $d$ joints has $k^d$ points; with $k=11$ and $d=7$ that is about 19 million. Three ways out are used. Learn a policy that climbs the critic (DDPG, TD3, SAC, Chapter 30). Give $Q$ a form whose maximum is known, for example a parabola in the action. Or search with samples, as QT-Opt does with the cross-entropy method, for actions of low dimension. A fourth way is to choose the joints one after the other, each from a small set, given the earlier ones.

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

**Q9 (math). "Why can Q-learning with step size $`1/n`$ be hopelessly slow?"** Take one state, one action, reward 1. The error follows $e_n=(1-(1-\gamma)/n)e_{n-1}$. The product of these factors behaves like $N^{-(1-\gamma)}$. For $\gamma=0.99$, after 100,000 updates 88.6 of the initial error of 100 are left, and halving it takes $2^{100}$ updates. The step $1/n$ gives all past targets the same weight, and the early ones were calculated from a wrong table. The step $1/n^\omega$ with $\frac12< \omega< 1$ forgets faster and has a polynomial bound (Even-Dar and Mansour). The step $1/(1+(1-\gamma)n)$ leaves exactly $e_0/(1+(1-\gamma)N)$ here. Follow-up: how many samples does Q-learning need with good steps? Of the order $\vert S\vert\vert A\vert/((1-\gamma)^4\varepsilon^2)$, one factor of the horizon more than planning with an estimated model, because the maximum is taken over noisy values.

**Q10 (math). "Derive the expected time for a random agent to open a combination lock of length $`n`$, and say what fixes it."** Let $E_k$ be the mean number of steps to reach place $k$. One more place needs one step, and with probability $\frac12$ everything starts again: $E_{k+1}=E_k+1+\frac12E_{k+1}$. So $E_{k+1}=2E_k+2$ and $E_n=2^{n+1}-2$. A greedy agent with zeros in its table behaves exactly like this, because all its values are ties. Optimism fixes it. If untried actions look best, each wrong action is tried a few times, and the time is of the order $n^2$. For $n=14$ the program needed 130 steps in place of 33,711. The general theorems are those on R-max, E3 and delayed Q-learning, and the regret bounds for Q-learning with bonuses.

**Q11 (depth). "Explain the deadly triad with a formula, not a slogan."** Look at the predictions and not at the weights. A mean update changes them by $\alpha KD(T^\ast Q-Q)$. The matrix $K$ says how strongly a correction at one pair moves another; $D$ contains the frequencies of the data. For a fixed greedy policy the part with $Q$ is $-\alpha KD(I-\gamma P_\pi)Q$. The values are stable if all eigenvalues of $KD(I-\gamma P_\pi)$ have positive real parts. Function approximation is $K$, off-policy data is $D$, bootstrapping is $\gamma P_\pi$. For a table $K=I$, and the update is a contraction. With generalization a sufficient condition is $(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i$ for each pair. It says that the influence of the others must be much smaller than the pair's own correction, and rare pairs violate it first. Each remedy acts on one letter: normalization on $K$, fresh data on $D$, $n$-step returns on $\gamma$, and the target network changes the iteration itself.

**Q12 (depth). "Why do recent agents train value functions with a classification loss?"** The network predicts probabilities of value bins, and the label is a small histogram around the target. The mean of the best histogram is the mean of the targets, so the goal is unchanged as long as the targets lie inside the range. What changes is the learning. The gradient with respect to the logits is "prediction minus label", two probability vectors, so its size is at most 2, however wrong the target is. With the squared error it grows with the error. Noisy targets that keep changing then do less damage, and larger networks become trainable. Farebrother et al. (2024) report this on several domains; in offline learning the results are mixed. The price is a range that must be chosen in advance.

**Q13 (math). "Which value does the Huber loss learn? Why could this matter for a critic?"** The squared error is smallest at the mean of the targets. For errors larger than 1 the Huber loss is a straight line, and it is smallest near the median. The Bellman equation is about means. Example: 95 percent of the steps have the target $1+0.99v$, and 5 percent are failures with the target 1. If the network predicts one number $v$ for all, the mean gives $v=16.8$, while the median ignores the failures and gives $v=100$. In our experiment on the pole, the agent without a target network exploded with the Huber loss and learned with the squared loss. The usual remedy keeps both advantages: scale the rewards so that typical errors are below 1, or limit the length of the whole gradient instead of the single errors.

**Q14 (depth). "Your predicted values are far below the real returns. Is this a problem of pessimism?"** First count the Bellman steps. With hard copies, a target network lets the news travel one step per copy. After $m$ copies an agent with rewards of 1 can know at most $(1-\gamma^m)/(1-\gamma)$. With $\gamma=0.99$ and $m=80$ this is 55, whatever the network does. Remedies are more frequent copies, $n$-step returns, a longer training or a better starting value, for example a bias of the last layer near the expected size. Only if the number of copies is several times $1/(1-\gamma)$ should you look for other causes: double or clipped targets, bins that end too early, clipped rewards, or true ends that are really time limits.

**Q15 (math). "How large is the bias of the uncorrected $`n`$-step target?"** Compare with $Q^\ast$. Let $\Delta(s,a)=V^\ast(s)-Q^\ast(s,a)\ge0$ be the loss of an action. Start at $Q^\ast(s_t,a_t)$ and expand one step: the mean of $r_{t+1}+\gamma V^\ast(s_{t+1})$ is $Q^\ast(s_t,a_t)$. Replace $V^\ast(s_{t+1})$ by $Q^\ast(s_{t+1},a_{t+1})+\Delta(s_{t+1},a_{t+1})$ and expand again. After $n$ steps, the mean of the $n$-step target built with $V^\ast$ is $Q^\ast(s_t,a_t)$ minus the mean of $\sum_{k=1}^{n-1}\gamma^k\Delta(s_{t+k},a_{t+k})$. So it is too low by the discounted losses of the recorded actions between the first and the last. With $\epsilon$-greedy data, small $\epsilon$ and $n=3$, only a small share of these terms is not zero, which explains why the shortcut is tolerable. For the robot with 10 percent wrong decisions, a wrong day costs 5 or 9 euros. With $n=3$ the bias is at most $0.1\cdot9\cdot(0.8+0.64)=1.3$.

**Q16 (coding). "Write the target of a masked, $`n`$-step Double DQN."** Say the shapes first: `total` and `factor` have the shape (batch), where `factor` is $\gamma^k$ after $k$ rewards and 0 at a true end. The arrays `online` and `frozen` have the shape (batch, actions).

```python
def double_target(total, factor, online, frozen, allowed):
    """Rows with factor 0 are true ends; they may have no allowed action."""
    rows = np.arange(len(total))
    choice = np.where(allowed, online, -np.inf).argmax(1)
    value = np.where(factor > 0, frozen[rows, choice], 0.0)
    return total + factor * value

import numpy as np
answer = double_target(np.array([2.8, 2.8]), np.array([0.81, 0.0]),
                       np.array([[2.0, 5, 99]] * 2), np.array([[7.0, 3, np.inf]] * 2),
                       np.array([[True, True, False], [False] * 3]))
print("targets", answer)
assert np.allclose(answer, [5.23, 2.8])
```

The infinite value in the test plays the role of rubbish that a network may produce for a forbidden action. Because the value is replaced *before* the multiplication, no "not a number" can arise.

**Q17 (design). "You have logs of 50 million sessions from an old recommendation policy and may run a small online test. Would you use Q-learning?"** Ask first whether a choice now changes later situations. If not, treat it as a contextual bandit, which avoids bootstrapping. If yes, for example because users come back, define state, action, reward and discount, and start with a simple method that stays close to the logs, such as imitation with a filter for good sessions. Q-learning on logs has one main danger: the maximum prefers actions that the logs do not contain. So check the coverage, restrict the maximum to actions with enough probability under the old policy, or use a conservative method (Chapter 30). Judge the result with an off-policy estimate and its interval, not with the TD loss. Then run a small online test with a guard on the main numbers. In that test the values can be corrected for the first time by data of the new policy.

**Q18 (research). "A paper reports that its new replay method beats DQN on 5 games with 3 seeds. What do you ask?"** How were the games chosen, and before or after seeing the results? Were both methods tuned with the same effort, and on which seeds? What are the intervals, computed over runs and games? With three seeds, chance often decides the order; in our experiment a version that is probably worse than the standard would have won every fifth such comparison. Is the comparison made at the same number of environment steps, of updates and of hours? Is the reference a present implementation or old numbers from a table? Which part causes the gain, the priorities or a changed effective step size? The last question is specific to replay methods, because sampling large errors more often has the same effect as larger steps.

## Exercises

The first nine exercises repeat main results. The others go from easy to hard. Most of them can be answered in an interview in a few minutes. "The robot" is always the battery robot with $\gamma=0.8$, whose best values are 25 and 20 at full and 11 and 20 at low battery (deliver, charge).

**Exercise 28.1.** Show that Expected SARSA with a greedy target policy reduces to Q-learning.

*Solution.* The greedy policy gives the probability 1 to the best action and 0 to the others. So $\sum_{a'}\pi(a'\mid s')Q(s',a')$ has only one term, $\max_{a'}Q(s',a')$. This is the target of Q-learning. In this sense Q-learning is a special case of Expected SARSA, with a target policy that differs from the behaviour.

**Exercise 28.2.** Ten actions all have true value 0, and estimates have independent $\mathcal{N}(0,1)$ errors. Estimate the bias of the max.

*Solution.* It is the mean of the largest of ten standard normal numbers, about 1.54. The programs of the laboratory and of the question section find 1.540 and 1.538. The rule $\sqrt{2\ln K}$ gives 2.15 and is too large for such a small $K$.

**Exercise 28.3.** In prioritized replay with exponent 0.6, three transitions have TD errors 2, 1, and 0.1 (with $\epsilon=0$). What are their sampling probabilities and their importance weights with $\beta=1$, normalized by the maximum weight?

*Solution.* The priorities are $2^{0.6}=1.516$, 1 and $0.1^{0.6}=0.251$, with the sum 2.767. So the probabilities are 0.548, 0.361 and 0.091. The weights $1/(3P)$ are 0.608, 0.923 and 3.67. Divided by the largest they are 0.166, 0.251 and 1. The step with the smallest error has the largest weight, because it is drawn so rarely.

**Exercise 28.4.** Why is Q-learning off-policy without importance sampling while $n$-step Q-learning is not?

*Solution.* The one-step target asks for the value of the action $a$ in $s$, whoever chose it, and then lets the update itself look for the best next action. No recorded action stands for the greedy policy. The $n$-step target contains the rewards of the recorded actions at the steps $t+1,\ldots,t+n-1$. They were chosen by the behaviour policy and are used as if the greedy policy had chosen them. To be exact one needs ratios, a cut at the first action that is not greedy, or tree backup.

**Exercise 28.5.** Compute the memory of a one-million-transition Atari replay buffer that stores each $84\times84$ frame once as uint8, plus actions, rewards, and done flags.

*Solution.* The pictures need $10^6\cdot7{,}056$ bytes, about 7.1 GB. An action and a flag need one byte each and a reward four bytes, together 6 MB. Stacks of four pictures as 32-bit numbers for both $s$ and $s'$ would need $10^6\cdot2\cdot4\cdot7{,}056\cdot4$ bytes, about 226 GB, which is 32 times as much.

**Exercise 28.6.** Show that with rescaled linear steps $\alpha_n=1/(1+(1-\gamma)n)$, single-state Q-learning with reward 1 has error exactly $e_0/(1+(1-\gamma)N)$ after $N$ updates.

*Solution.* One update multiplies the error by $1-(1-\gamma)\alpha_n=\frac{1+(1-\gamma)(n-1)}{1+(1-\gamma)n}$. The numerator for $n$ is the denominator for $n-1$. In the product from 1 to $N$ everything cancels except the first numerator, 1, and the last denominator, $1+(1-\gamma)N$.

**Exercise 28.7.** In the combination lock, a dithering agent advances with probability $p$ instead of $\frac12$. Generalize $E_n$.

*Solution.* $E_{k+1}=E_k+1+(1-p)E_{k+1}$ gives $E_{k+1}=(E_k+1)/p$. Starting from $E_0=0$ we get $E_n=p^{-1}+p^{-2}+\cdots+p^{-n}=\frac{p^{-n}-1}{1-p}$. For $p=\frac12$ this is $2^{n+1}-2$. With $k$ actions and no information $p=1/k$, and the time is of the order $k^n$.

**Exercise 28.8.** Derive the max-norm Lipschitz constant of $U(Q)=Q+\alpha KD(T^\ast Q-Q)$ and the sufficient condition for a contraction.

*Solution.* Take two tables with the distance 1 in the largest entry, and look at row $i$ of $U(Q)-U(Q')$. The own entry contributes at most $\vert1-\alpha K_{ii}d_i\vert$, each other entry $\alpha\vert K_{ij}\vert d_j$. The targets differ by at most $\gamma$ and contribute $\alpha\gamma\vert K_{ij}\vert d_j$ for every $j$. If $\alpha K_{ii}d_i\le1$, the sum is $1-\alpha(1-\gamma)K_{ii}d_i+\alpha(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j$. It is below 1 exactly if $(1+\gamma)\sum_{j\ne i}\vert K_{ij}\vert d_j<(1-\gamma)K_{ii}d_i$.

**Exercise 28.9.** Why does the HL-Gauss cross-entropy have a bounded gradient with respect to the logits, and what is the corresponding statement for the squared error?

*Solution.* The loss is $-\sum_jp_j\log q_j$ with $q=\mathrm{softmax}(\ell)$. Since $\log q_j=\ell_j-\log\sum_ke^{\ell_k}$, the derivative with respect to $\ell_i$ is $-p_i+q_i\sum_jp_j=q_i-p_i$. Both are probabilities, so the absolute values sum to at most 2. The derivative of $(\hat Q-y)^2$ is $2(\hat Q-y)$ and has no limit.

### More practice, from easy to hard

**Exercise 28.10.** The table says $Q(L,\text{deliver})=6$ and $Q(L,\text{charge})=10$, and $Q(F,\text{deliver})=12$. The robot delivers with a full battery, earns 7 and finds a low battery. It then delivers. With $\alpha=0.5$, what do SARSA and Q-learning write into $Q(F,\text{deliver})$?

*Solution.* SARSA: the target is $7+0.8\cdot6=11.8$, the new value 11.9. Q-learning: the target is $7+0.8\cdot10=15$, the new value 13.5.

**Exercise 28.11.** In the last exercise the robot chooses the better action with probability 0.9. What is the target of Expected SARSA?

*Solution.* The mean value is $0.9\cdot10+0.1\cdot6=9.6$, so the target is $7+7.68=14.68$.

**Exercise 28.12.** The robot delivers with a low battery and breaks down (reward −1). A program computes the target $-1+0.8\max_aQ(\text{end},a)$, and the network gives 9 for the state "end". What is wrong and how large is the error?

*Solution.* After a true end nothing follows, so the target is −1. The program uses 6.2, which is 7.2 too high. Networks give *some* number for every input, also for a state that has no future. The factor $1-d$ must remove it.

**Exercise 28.13.** With $\epsilon=0.1$, where the random choice is made among all five actions, how often is the greedy action taken?

*Solution.* $0.9+0.1/5=0.92$. If the random choice excludes the greedy action, it is 0.9.

**Exercise 28.14.** Two actions have the values 2 and 3. How likely is the second under softmax with $\tau=1$ and with $\tau=0.1$? What happens if all rewards are multiplied by 10?

*Solution.* The probability is $1/(1+e^{-1/\tau})$, so 0.731 and 0.99995. If the rewards and values are ten times larger, $\tau=1$ behaves as 0.1 did before. The temperature must be scaled with the rewards.

**Exercise 28.15.** The learning network gives $(4,6,5)$ and the frozen one $(7,3,4)$ for the next state, with $r=2$ and $\gamma=0.5$. Calculate the targets of DQN and Double DQN, and the target that takes the smaller of the two networks at the action selected by the learning one.

*Solution.* DQN: $2+0.5\cdot7=5.5$. Double DQN selects the second action and gives $2+0.5\cdot3=3.5$. The smaller value at the second action is $\min(6,3)=3$, so the third target is 3.5 as well.

**Exercise 28.16.** A network has the outputs $V=5$ and $A=(2,0,-5)$. Calculate $Q$ with the mean subtracted and with the maximum subtracted. Which has the property that $V$ is the value of the best action?

*Solution.* The mean is −1, so $Q=(8,6,1)$. With the maximum 2, $Q=(5,3,-2)$, and the best action has the value $V=5$. This second form has the nicer meaning. The mean is used because it changes slowly, while the maximum jumps from one action to another. The order of the actions is the same.

**Exercise 28.17.** Calculate the Huber loss and its slope for the errors 0.5, 1 and 4.

*Solution.* The losses are 0.125, 0.5 and 3.5. The slopes are 0.5, 1 and 1.

**Exercise 28.18.** An agent has seen 200 million Atari frames with an action repeat of 4 and one update per four decisions. How many decisions, updates and target copies (one per 10,000 updates) were made?

*Solution.* 50 million decisions, 12.5 million updates and 1,250 copies. With one step per copy the news can travel 1,250 steps, enough for $\gamma=0.99$.

**Exercise 28.19.** Slow averaging uses $\tau=0.01$. What is the mean age of the target network, and which hard period has the same mean age?

*Solution.* $(1-0.01)/0.01=99$ updates. A hard copy every $C$ updates has the mean age $(C-1)/2$, so $C=199$.

**Exercise 28.20.** A count bonus $c/\sqrt N$ is added only when choosing actions. In a corridor the only untried action lies ten steps away. Why will the agent not go there? What changes if the bonus is part of the reward in the target?

*Solution.* At the present place both actions have been tried often, so their bonuses are small and nothing points to the end of the corridor. In the target the bonus becomes a part of the value of the last place. The next updates carry it to the places before it, discounted by $\gamma$ per step, and the agent is drawn there. The unknown must be passed back like a reward.

**Exercise 28.21.** Project the return distribution "7 with probability 0.6, 12 with probability 0.4" onto bins at $0,5,10$. Check mass and mean.

*Solution.* 7 lies between 5 and 10: share 0.6 to 5 and 0.4 to 10, so the masses are 0.36 and 0.24. 12 is clipped to 10 with the mass 0.4. The result is $(0,0.36,0.64)$ with the mass 1 and the mean $1.8+6.4=8.2$. The true mean is $4.2+4.8=9$. The clipping of 12 to 10 costs $0.4\cdot2=0.8$.

**Exercise 28.22.** Samples of a return are 0, 0, 0 and 10. Which numbers minimize the squared loss, the absolute loss, and the quantile loss at the level 0.9?

*Solution.* The mean 2.5, the median 0, and 10. (For the level 0.9 at least 90 percent of the samples must not lie above the number, and only 10 achieves this.)

**Exercise 28.23.** The double estimator is used with two actions with true values 1 and 0. The selecting table picks the wrong action with probability 0.3. What is the mean report? What is the largest underestimation that any error probability can cause?

*Solution.* $0.7\cdot1+0.3\cdot0=0.7$, so 0.3 too low. The error is "probability times gap", so it is at most the gap 1.

**Exercise 28.24.** Show that the uniform distribution of errors on $(-1,1)$ gives the overestimation $\frac{m-1}{m+1}$ for $m$ actions of equal value.

*Solution.* The largest of $m$ independent numbers is below $x$ with the probability $\big(\frac{1+x}2\big)^m$. Substitute $u=\frac{1+x}2$, which is uniform on $(0,1)$. The mean of the largest $u$ is $\int_0^1u\cdot mu^{m-1}du=\frac m{m+1}$. So the mean of the largest $x=2u-1$ is $\frac{2m}{m+1}-1=\frac{m-1}{m+1}$. For two actions it is $\frac13$, for ten 0.82. This is the example in the paper on Double DQN, which goes back to Thrun and Schwartz (1993).

**Exercise 28.25.** A critic is wrong by at most $\eta=0.5$ in every entry. In which states of the robot could the greedy policy change?

*Solution.* A change needs a gap smaller than $2\eta=1$. The gaps are 5 at full and 9 at low battery. So the policy does not change, and nothing is lost. The general bound $2\eta/(1-\gamma)=5$ is far from this case. Large gaps between the actions protect a policy against errors of the critic.

**Exercise 28.26.** Fitted Q iteration makes an error of at most $\epsilon=0.1$ in every period, with $\gamma=0.95$. Bound the final error of the values and the loss of the policy.

*Solution.* The values are wrong by at most $0.1/0.05=2$. The loss of the policy is at most $2\cdot2/0.05=80$. If the rewards are at most 1, all values are at most 20, so the second bound says nothing at all. Worst-case bounds show how things scale and are rarely useful as numbers.

**Exercise 28.27.** Tree backup with the greedy target policy uses a recorded path in which the first two later actions were greedy and the third was not. Where does the return stop, and what stands there?

*Solution.* A greedy action has the probability 1, so the return follows the first two. At the third state the taken action has the probability 0. The recorded rest is dropped, and the maximum of the table at this state takes its place. For a greedy target policy, tree backup and cutting at the first exploring action are the same.

**Exercise 28.28.** Soft values: two actions with $Q=(1,1)$ and $\alpha=0.5$. Calculate the soft maximum and explain the surplus.

*Solution.* $0.5\ln(2e^{2})=1+0.5\ln2=1.347$. The policy chooses both with probability $\frac12$, and the entropy bonus is $0.5\ln2$. The upper bound $\max Q+\alpha\ln K$ is reached because all actions are equal.

**Exercise 28.29.** The last layer of a duelling network has free outputs $V$ and $A_1,\ldots,A_K$. A gradient step with step size $\alpha$ corrects $Q_1$ by an error $\delta$. How much do $Q_1$ and the other $Q_b$ change?

*Solution.* $Q_1=V+A_1-\bar A$ with the mean $\bar A$. The derivatives are 1 for $V$, $1-\frac1K$ for $A_1$ and $-\frac1K$ for each other $A_b$. The step changes these outputs by $\alpha\delta$ times the derivatives. So $V$ grows by $\alpha\delta$. The changes of the advantages sum to $(1-\frac1K)-(K-1)\frac1K=0$, so $\bar A$ stays. Hence $Q_1$ grows by $\alpha\delta(2-\frac1K)$ and each other one by $\alpha\delta(1-\frac1K)$. For $K=18$ these are 1.94 and 0.94. Without the split, only $Q_1$ would change at this layer.

**Exercise 28.30.** In the pole experiment every reward is 1. Show that after $m$ copies of the target network, one-step targets built from a first network near 0 stay below $100(1-0.99^m)$, approximately. After how many copies can the values reach 90?

*Solution.* With values near 0 the first targets are at most 1. After the first copy they are at most $1+\gamma$, and after $m$ periods $1+\gamma+\cdots+\gamma^{m-1}=\frac{1-\gamma^m}{1-\gamma}$. We need $0.99^m\le0.1$, so $m\ge\ln0.1/\ln0.99=229.1$, hence 230. With three-step returns 77 copies are enough.

**Exercise 28.31.** A constant prediction $v$ is trained with one-step targets, reward 1, $\gamma=0.9$, and a share of 20 percent true ends. Where does the squared loss settle, and where does a loss that finds the median settle?

*Solution.* Mean: $v=1+0.9\cdot0.8v$, so $v=1/0.28=3.57$. Median: more than half of the targets are $1+0.9v$, so $v=10$. The second learner does not know that anything ever ends.

**Exercise 28.32.** Prove that Q-learning's values never leave the interval from $-B$ to $B$ with $B=R_{\max}/(1-\gamma)$, if they start inside and all steps lie between 0 and 1. Why does this not contradict the divergence of deep Q-learning?

*Solution.* If all entries are inside, a target is at most $R_{\max}+\gamma B=B$ in size. The new entry is a mixture of the old one and the target, so it is inside, too. The proof uses that an update changes *only* the visited entry and moves it *towards* the target. In a network, an update at one state moves the prediction at others, away from their own targets and possibly beyond $B$.

**Exercise 28.33.** Show that realizability does not imply completeness, with an example of one parameter, and that adding functions can destroy completeness.

*Solution.* Two states with the predictions $(\theta,2\theta)$, no rewards, the first leads to the second and the second to itself. The solution $(0,0)$ is in the set. The target of $(\theta,2\theta)$ is $(2\gamma\theta,2\gamma\theta)$, which is not in the set for $\theta\ne0$. So the set is realizable and not complete. The smaller set that contains only $(0,0)$ is complete, because its target is $(0,0)$ again.

**Exercise 28.34.** Which replay probabilities give the smallest variance of the corrected gradient $g_i/(NP(i))$? Assume numbers $g_i$.

*Solution.* The mean is fixed, so minimize the mean square $\sum_iP(i)\frac{g_i^2}{N^2P(i)^2}=\frac1{N^2}\sum_i\frac{g_i^2}{P(i)}$ under $\sum_iP(i)=1$. With a Lagrange multiplier, $g_i^2/P(i)^2$ must be the same for all $i$, so $P(i)\propto\vert g_i\vert$. For a network the gradient is the TD error times the gradient of the prediction. The TD error alone is therefore only a substitute. And in the example with $(10,0)$ the optimal choice draws the first step always, with variance zero.

**Exercise 28.35.** Q-learning runs on the two-state example with predictions $\theta$ and $2\theta$ where the data contain the first state with probability $p$ and the second with $1-p$. The second state leads to itself. For which $p$ does $\theta$ explode?

*Solution.* The mean update is $p(2\gamma\theta-\theta)\cdot1+(1-p)(2\gamma\theta-2\theta)\cdot2$. The factor of $\theta$ is $p(2\gamma-1)-4(1-p)(1-\gamma)$. It is positive if $p>\frac{4(1-\gamma)}{4(1-\gamma)+2\gamma-1}$. For $\gamma=0.9$ this is $0.4/1.2=\frac13$. For $\gamma=0.99$ it is $0.04/1.02=0.039$. The longer the horizon, the less it takes.

**Exercise 28.36.** Design an experiment that decides whether an improvement by prioritized replay comes from the *order* of the samples or only from *larger effective steps*.

*Solution.* Compare four agents, each with its own tuned learning rate: uniform replay; prioritized replay with full correction; prioritized replay without correction; uniform replay whose loss is multiplied by the priority. The last one has the same mean update as the uncorrected prioritized agent, but draws uniformly. If it does as well, the order and the lower noise are not the reason. Log the length of the parameter changes, so that the effective steps can be compared. Use many seeds, report intervals, and include one task with noisy rewards, where the hypothesis "surprise is useful" should fail.

## Fundamentals and follow-up

### Q-learning and terminal states

**Fundamentals.** An action leads directly to a terminal state with reward 3. What is the one-step target if the episode ends at that transition?

**Follow-up.** A stored action value is 6, the next state has two possible action values 1 and 4, the reward is 2, the discount is $1/2$ and the learning rate is $1/4$. Find the Q-learning update.

### Worked solutions

**Fundamentals.** The target is 3. The task is over, so nothing follows, and the value of the end counts as zero. The reward of the last step itself does count.

**Follow-up.** The target is $2+\frac12\max(1,4)=4$. The old value is 6, so the error is $4-6=-2$, and the new value is $6+\frac14\cdot(-2)=5.5$. SARSA would need to know which action is taken next. If it is the one with the value 1, its target is 2.5 and its new value $6+\frac14(2.5-6)=5.125$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

**Books and notes.** Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., freely available from the authors), chapters 6, 7 and 11, covers SARSA, Q-learning, double learning, multi-step methods with tree backup, and the deadly triad. Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) surveys value-based deep learning. *Algorithms for Decision Making* ([B07](source:B07)) covers exploration and model-free methods.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter. Of some papers we also read the parts that we quote: Rainbow (text of the ablation and the table of settings), C51 (the sections on the projection), and, as summaries of the full page, Double DQN, prioritized replay, noisy networks, Achiam et al., van Hasselt et al. (2018) and Fedus et al. (2020). None of their experiments was repeated. Many works of 2026 are preprints without review.

**The agents.** Mnih et al., ["Playing Atari with deep reinforcement learning"](https://arxiv.org/abs/1312.5602) (2013); van Hasselt, Guez and Silver, ["Deep reinforcement learning with double Q-learning"](https://arxiv.org/abs/1509.06461) (2016); Wang et al., ["Dueling network architectures"](https://arxiv.org/abs/1511.06581) (2016); Schaul et al., ["Prioritized experience replay"](https://arxiv.org/abs/1511.05952) (2016); Bellemare, Dabney and Munos, ["A distributional perspective on reinforcement learning"](https://arxiv.org/abs/1707.06887) (C51, 2017); Dabney et al., ["Distributional reinforcement learning with quantile regression"](https://arxiv.org/abs/1710.10044) (2018); Dabney et al., ["Implicit quantile networks"](https://arxiv.org/abs/1806.06923) (2018); Fortunato et al., ["Noisy networks for exploration"](https://arxiv.org/abs/1706.10295) (2018); Hessel et al., ["Rainbow"](https://arxiv.org/abs/1710.02298) (2018); Haarnoja et al., ["Reinforcement learning with deep energy-based policies"](https://arxiv.org/abs/1702.08165) (soft Q-learning, 2017); Vieillard, Pietquin and Geist, ["Munchausen reinforcement learning"](https://arxiv.org/abs/2007.14430) (2020); Pohlen et al., ["Observe and look further"](https://arxiv.org/abs/1805.11593) (2018).

**Memory and many actors.** Hausknecht and Stone, ["Deep recurrent Q-learning for partially observable MDPs"](https://arxiv.org/abs/1507.06527) (2015); Horgan et al., ["Distributed prioritized experience replay"](https://arxiv.org/abs/1803.00933) (Ape-X, 2018); Kapturowski et al., "Recurrent experience replay in distributed reinforcement learning" (R2D2, 2019, seen only through search extracts); Badia et al., ["Agent57"](https://arxiv.org/abs/2003.13350) (2020); Kapturowski et al., ["Human-level Atari 200x faster"](https://arxiv.org/abs/2209.07550) (2022).

**Several steps, replay, overestimation.** De Asis et al., ["Multi-step reinforcement learning: a unifying algorithm"](https://arxiv.org/abs/1703.01327) (2018); Hernandez-Garcia and Sutton, ["Understanding multi-step deep reinforcement learning"](https://arxiv.org/abs/1901.07510) (2019); Zhang and Sutton, ["A deeper look at experience replay"](https://arxiv.org/abs/1712.01275) (2017); Fedus et al., ["Revisiting fundamentals of experience replay"](https://arxiv.org/abs/2007.06700) (2020); Carrasco-Davis et al., ["Uncertainty prioritized experience replay"](https://arxiv.org/abs/2506.09270) (2025); Lan et al., ["Maxmin Q-learning"](https://arxiv.org/abs/2002.06487) (2020); Weng et al., ["The mean-squared error of double Q-learning"](https://arxiv.org/abs/2007.05034) (2020); Nagarajan, White and Machado, ["Deep double Q-learning"](https://arxiv.org/abs/2507.00275) (2025); Nagarajan et al., ["Accelerating Q-learning through efficient value-sharing across actions"](https://arxiv.org/abs/2606.29806) (2026); Lee, ["Sign-separated asymmetric finite-time error analysis of Q-learning"](https://arxiv.org/abs/2605.16103) (2026).

**Exploration.** Osband, Russo and Van Roy, ["(More) efficient reinforcement learning via posterior sampling"](https://arxiv.org/abs/1306.0940) (2013); Jin et al., ["Is Q-learning provably efficient?"](https://arxiv.org/abs/1807.03765) (2018); Dabney, Ostrovski and Barreto, ["Temporally-extended ε-greedy exploration"](https://arxiv.org/abs/2006.01782) (2020); Dann et al., ["Guarantees for epsilon-greedy reinforcement learning with function approximation"](https://arxiv.org/abs/2206.09421) (2022); Ecoffet et al., ["Go-Explore"](https://arxiv.org/abs/1901.10995) (2019). For further study: bootstrapped DQN ([Osband et al., 2016](https://arxiv.org/abs/1602.04621)) keeps several value functions and follows one of them for a whole episode, and Agrawal et al. ([2025](https://arxiv.org/abs/2506.00917)) prove a regret bound for Q-learning with posterior sampling.

**Theory.** Li, Cai, Chen et al., ["Is Q-learning minimax optimal?"](https://arxiv.org/abs/2102.06548) (2021, journal version 2024); Wainwright, ["Variance-reduced Q-learning is minimax optimal"](https://arxiv.org/abs/1906.04697) (2019); Achiam, Knight and Abbeel, ["Towards characterizing divergence in deep Q-learning"](https://arxiv.org/abs/1903.08894) (2019); van Hasselt et al., ["Deep reinforcement learning and the deadly triad"](https://arxiv.org/abs/1812.02648) (2018); Che et al., ["Target networks and over-parameterization stabilize off-policy bootstrapping"](https://arxiv.org/abs/2405.21043) (2024); Kumar et al., ["Implicit under-parameterization"](https://arxiv.org/abs/2010.14498) (2021); Chen and Jiang, ["Information-theoretic considerations in batch reinforcement learning"](https://arxiv.org/abs/1905.00360) (2019); Wang, Foster and Kakade, ["What are the statistical limits of offline RL with linear function approximation?"](https://arxiv.org/abs/2010.11895) (2020); Lyle, Castro and Bellemare, ["A comparative analysis of expected and distributional reinforcement learning"](https://arxiv.org/abs/1901.11084) (2019); Wang et al., ["The benefits of being distributional"](https://arxiv.org/abs/2305.15703) (2023); Weissmann et al., ["The role of target update frequencies in Q-learning"](https://arxiv.org/abs/2602.03911) (2026), and the [extension to Markovian data](https://arxiv.org/abs/2612.27450) (2026). Of Even-Dar and Mansour, ["Learning rates for Q-learning"](https://jmlr.org/papers/v5/evendar03a.html) (2003), only the abstract and descriptions in later papers were seen.

**Scaling, plasticity, recent agents.** Farebrother et al., ["Stop regressing"](https://arxiv.org/abs/2403.03950) (2024); Tarasov, Brilliantov and Kharlapenko, ["Is value functions estimation with classification plug-and-play for offline reinforcement learning?"](https://arxiv.org/abs/2406.06309) (2024); Schwarzer et al., ["Bigger, better, faster"](https://arxiv.org/abs/2305.19452) (BBF, 2023); Obando-Ceron et al., ["Mixtures of experts unlock parameter scaling for deep RL"](https://arxiv.org/abs/2402.08609) and ["A pruned network is a good network"](https://arxiv.org/abs/2402.12479) (2024); Lee et al., ["SimBa"](https://arxiv.org/abs/2410.09754) (2024) and ["Hyperspherical normalization"](https://arxiv.org/abs/2502.15280) (SimbaV2, 2025); Nauman et al., ["Bigger, regularized, optimistic"](https://arxiv.org/abs/2405.16158) (BRO, 2024); Bhatt et al., ["CrossQ"](https://arxiv.org/abs/1902.05605) (2024); Gallici et al., ["Simplifying deep temporal difference learning"](https://arxiv.org/abs/2407.04811) (PQN, 2024); Kooi, Yang and François-Lavet, ["Hadamax encoding"](https://arxiv.org/abs/2505.15345) (2025); Palenicek et al., ["On BatchNorm forward modes in value-based reinforcement learning"](https://arxiv.org/abs/2609.06421) (2026); Wang et al., ["1000 layer networks for self-supervised RL"](https://arxiv.org/abs/2503.14858) (2025); Rybkin et al., ["Value-based deep RL scales predictably"](https://arxiv.org/abs/2502.04327) (2025); Fu et al., ["Compute-optimal scaling for value-based deep RL"](https://arxiv.org/abs/2508.14881) (2025); Vincent et al., ["Bridging the performance gap between target-free and target-based reinforcement learning"](https://arxiv.org/abs/2506.04398) (2025); Ramaswamy and Linder, ["Do we need target networks in deep Q-learning?"](https://arxiv.org/abs/2612.31470) (2026); Clark et al., ["Beyond the Rainbow"](https://arxiv.org/abs/2411.03820) (2024); Nikishin et al., ["The primacy bias in deep reinforcement learning"](https://arxiv.org/abs/2205.07802) (2022); D'Oro et al., ["Sample-efficient reinforcement learning by breaking the replay ratio barrier"](https://iclr.cc/virtual/2023/poster/11457) (2023, abstract seen as a search extract); Sokar et al., ["The dormant neuron phenomenon"](https://arxiv.org/abs/2302.12902) (2023); Hussing et al., ["Dissecting deep RL with high update ratios"](https://arxiv.org/abs/2403.05996) (2024); Bu et al., ["Dormant but not diverging"](https://arxiv.org/abs/2609.32819) (2026); Asadi, Fakoor and Sabach, ["Resetting the optimizer in deep RL"](https://arxiv.org/abs/2306.17833) (2023); Wang et al., ["Off-policy value-based reinforcement learning for large language models"](https://arxiv.org/abs/2603.23355) (2026); Shan et al., ["Bringing value models back"](https://arxiv.org/abs/2604.10701) (2026).

**Evaluation.** Agarwal et al., ["Deep reinforcement learning at the edge of the statistical precipice"](https://arxiv.org/abs/2108.13264) (2021); Machado et al., ["Revisiting the Arcade Learning Environment"](https://arxiv.org/abs/1709.06009) (2018); Obando-Ceron and Castro, ["Revisiting Rainbow"](https://arxiv.org/abs/2011.14826) (2021); Tanaka and Mahmood, ["Performance variation in deep reinforcement learning"](https://arxiv.org/abs/2606.06746) (2026). The repetition probability 0.25 of sticky actions is not in the abstract and is cited from common use.

**Not opened again for this edition,** and cited from the earlier one or from the textbooks: Watkins (1989) and Watkins and Dayan (1992); Rummery and Niranjan (1994); Thrun and Schwartz (1993); Tsitsiklis (1994); Jaakkola, Jordan and Singh (1994); Baird (1995); Singh, Jaakkola, Littman and Szepesvári (2000); Kearns and Singh (2002); Brafman and Tennenholtz (2002); Strehl et al. (2006); Munos (2007); Munos and Szepesvári (2008); van Hasselt (2010); Mnih et al., "Human-level control through deep reinforcement learning" (Nature, 2015), whose settings we give from the earlier edition and later reimplementations; Imani and White (2018) for HL-Gauss; Dabney et al. (2020) on dopamine.

**Programs.** All programs ran on a CPU. The comparison on the pole uses one small task, short training, small networks, three learning rates and 12 seeds. It shows mechanisms and does not rank methods for other tasks. The numbers depend on the version of PyTorch and slightly on the number of threads.

**Reported questions.** The question on DQN is a part of [a reported Amazon screen](https://prachub.com/interview-questions/derive-and-compare-core-ml-and-rl-methods) on PracHub (data scientist, October 2025). Two others follow [a PracHub guide on Q-learning](https://prachub.com/resources/q-learning-interview-questions-bellman-targets-terminal-states-and-off-policy-updates) (2026), which names no company and does not claim to describe the interviews of any employer. We saw the pages as summaries. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
