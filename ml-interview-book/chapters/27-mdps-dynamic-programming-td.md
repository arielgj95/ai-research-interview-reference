# Markov decision processes, dynamic programming, and temporal-difference learning

A delivery robot earns money for every parcel. With a full battery it should simply drive. With a low battery it has a choice. It can deliver one more parcel and risk standing still in the street, or it can go home and charge, which earns nothing today. The second choice looks worse if we count only today's money. It is better if we count the days that follow. Reinforcement learning studies decisions of this kind: an action brings a reward now, and it also decides which situations come later.

This chapter answers three questions. How can we write such a problem down so that a computer can work with it? If we know how the world behaves, how do we calculate the best plan? And if we do not know it, how do we estimate from experience how good a plan is? The first answer is the *Markov decision process*, the second is *dynamic programming*, and the third is *Monte Carlo and temporal-difference learning*. Choosing better actions from experience is the subject of Chapters 28 to 31. Those chapters rest on the ideas of this one.

![The environment averages stochastic outcomes; the policy chooses among action values.](../diagrams/foundation-bellman.svg)

**What you should know.** You need averages and conditional probabilities, a little matrix algebra (solving a linear system, eigenvalues in the later sections), and the idea of stochastic gradient descent. Every term of reinforcement learning is explained when it first appears.

## Markov decision processes

### A robot, a battery and two decisions

We use one example through the whole chapter. It is small enough for paper. Our robot has a battery that is either *full* or *low*. Each morning it chooses one of two actions: *deliver* or *charge*.

If the battery is full and the robot delivers, it earns 7 euros. In the evening the battery is still full with probability $1/2$ and low with probability $1/2$. If the battery is low and the robot delivers, it takes a gamble. With probability $1/2$ it comes back, earns 7 euros, and the battery is still low. With probability $1/2$ it stops in the street. Then somebody has to fetch it, which costs 1 euro, and the job is over for good. If the robot charges, it earns nothing, and the next morning the battery is full.

| battery | action | what can happen | mean reward |
|---|---|---|---:|
| full | deliver | +7 and full (1/2), or +7 and low (1/2) | 7 |
| full | charge | 0 and full | 0 |
| low | deliver | +7 and low (1/2), or −1 and the end (1/2) | 3 |
| low | charge | 0 and full | 0 |

The numbers are invented, so that the results come out round. The question is what the robot should do when the battery is low. Delivering brings 3 euros on average, charging brings nothing. A robot that looks only at the next reward would always deliver. We will see that this is a bad plan, and we will calculate exactly how bad.

### The model

The example contains everything that a *Markov decision process* (MDP) needs. A **state** $s$ describes the situation in which a decision is made; here it is the battery level. The set of all states is $\mathcal S$. An **action** $a$ is what the decision maker, called the **agent**, can choose, and $\mathcal A$ is the set of actions. Everything outside the agent is the **environment**. The **transition probability** $P(s'\mid s,a)$ is the chance that the next state is $s'$ if we choose $a$ in $s$. The **reward** is a number that arrives with every step, and $R(s,a)$ is its mean. The last ingredient is the **discount factor** $\gamma$, a number with $0\le\gamma<1$ that says how much a later reward counts. An MDP is the collection $(\mathcal S,\mathcal A,P,R,\gamma)$. In this chapter we assume a finite number of states and actions and bounded rewards, unless we say otherwise.

Time runs in steps $t=0,1,2,\ldots$ At step $t$ the agent sees the state $s_t$ and chooses the action $a_t$. The environment answers with the reward $r_{t+1}$ and the next state $s_{t+1}$. The index of the reward is $t+1$ because it arrives together with the next state. Some books write $r_t$ for the same number. In programs, `rewards[t]` is usually the reward that follows `actions[t]`, so it is our $r_{t+1}$. State your convention before you calculate anything in an interview.

A **policy** $\pi$ is the rule by which the agent acts: $\pi(a\mid s)$ is the probability of choosing $a$ in $s$. A *deterministic* policy always chooses the same action in the same state, and we then write $\pi(s)$ for this action. Two policies of the robot will follow us. The **bold** robot always delivers. The **careful** robot delivers when the battery is full and charges when it is low. If we fix a policy, no choice is left, and the MDP becomes a *Markov reward process*: a random walk through the states with a reward at each step.

**The Markov property** gives the model its name. It says that the present state contains everything from the past that matters for the future:

```math
P(s_{t+1},r_{t+1}\mid s_t,a_t,s_{t-1},a_{t-1},\ldots)=P(s_{t+1},r_{t+1}\mid s_t,a_t).
```

This is less a statement about the world than a demand on our description of it. Suppose the battery were old and lasted longer after a warm night. Then "low" would not be a sufficient description, because the chance of coming home would also depend on last night's temperature. We could repair this by adding the temperature to the state. A well-known case is a video game. One picture shows where the ball is, but not where it flies. The last few pictures together show both, so a stack of pictures can serve as the state. The text that a language model has written so far, together with the prompt, is another example. The next token depends on exactly this text, so the state is Markov by construction.

Often the agent cannot see the state. It gets an **observation** $o_t$, for example a lamp that is sometimes wrong. Such a problem is a *partially observable MDP* (POMDP). The agent must then act on the history of what it saw, or on a summary of it. The section "Partial observability and belief states" shows how the robot does this.

### Reward, return and discount

The reward is what one step brings. The **return** $G_t$ is what counts in the end, the sum of all later rewards, each multiplied by a power of the discount:

```math
G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\cdots=\sum_{k=0}^\infty\gamma^kr_{t+k+1}.
```

Take $\gamma=0.8$ and a bold robot with the rewards $7,7,-1$, after which everything ends. Its return from the start is $7+0.8\cdot7+0.64\cdot(-1)=11.96$.

There is a simpler way to calculate this, and it is the root of the whole chapter. Pull the factor $\gamma$ out of all terms but the first. What remains in the bracket is the return one step later:

```math
G_t=r_{t+1}+\gamma\big(r_{t+2}+\gamma r_{t+3}+\cdots\big)=r_{t+1}+\gamma G_{t+1}.
```

So we can calculate all returns of an episode by walking backwards. The last return is −1. The one before is $7+0.8\cdot(-1)=6.2$. The first is $7+0.8\cdot6.2=11.96$. Every Bellman equation below is an average of this one line.

Why do we discount at all? There are three reasons. The first is mathematical. If every reward is at most $R_{\max}$ in size, the return is at most $R_{\max}(1+\gamma+\gamma^2+\cdots)=R_{\max}/(1-\gamma)$, so it stays finite even if the process never stops. The second is a preference: money today is worth more than money next year. The third is a risk of ending. Suppose the world stops after each step with probability $1-\gamma$. Then the reward $k$ steps later is received with probability $\gamma^k$, and the undiscounted sum has the mean that the discounted sum has. In this reading, the average remaining life is $1/(1-\gamma)$ steps. This number is called the **effective horizon**. For $\gamma=0.8$ it is 5 steps, for $\gamma=0.99$ it is 100.

A task is **episodic** if it ends at some point in a **terminal state**. The run from the start to the end is an **episode**. After the end no rewards come, so the value of a terminal state is zero. The bold robot lives in an episodic task. A task without an end is **continuing**. The careful robot never stops in the street, so its task goes on forever.

### Value functions

One return depends on luck. To judge a policy we take the mean over the luck. The **state-value function** $V^\pi(s)$ is the expected return if we start in $s$ and follow $\pi$:

```math
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s].
```

To judge a single action, we need a second function. The **action-value function** $Q^\pi(s,a)$ is the expected return if we take the action $a$ first, whether $\pi$ would do so or not, and follow $\pi$ from the next step on:

```math
Q^\pi(s,a)=\mathbb E[G_t\mid\text{start at }s,\ \text{take }a,\ \text{then follow }\pi].
```

It answers a practical question: what if I did something different just this once?

The two functions belong together. Averaging the action values with the probabilities of the policy gives the state value. And one step of the return formula connects an action value with the values of the next states:

```math
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),\qquad Q^\pi(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s').
```

The difference $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ is the **advantage**. It says how much better or worse the action $a$ is than what the policy does on average. Averaged over the policy's own actions, the advantage is $\sum_a\pi(a\mid s)Q^\pi(s,a)-V^\pi(s)=0$. A positive advantage of some action therefore shows that the policy can be improved.

### The Bellman expectation equation

We now calculate a value without simulating anything. Take the mean of $G_t=r_{t+1}+\gamma G_{t+1}$, given $s_t=s$. The mean of the first part is the mean reward. For the second part, look at each possible next state $s'$. By the Markov property the mean return from there is $V^\pi(s')$, no matter how we got there. Weighting with the probabilities gives the **Bellman expectation equation**:

```math
V^\pi(s)=\sum_a\pi(a\mid s)\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\Big].
```

In words: the value of a state is the mean reward of the next step plus the discounted mean value of the place where we land.

*By hand, the bold robot.* Write $V_F$ and $V_L$ for the values of the full and the low battery, with $\gamma=0.8$. With a low battery the robot gets 3 euros on average and is back with probability $1/2$, so $V_L=3+0.8\cdot\frac12V_L$. This gives $0.6V_L=3$ and $V_L=5$. With a full battery, $V_F=7+0.4V_F+0.4V_L$, so $0.6V_F=9$ and $V_F=15$.

*By hand, the careful robot.* Now $V_L=0+0.8V_F$, because charging earns nothing and leads to a full battery. And $V_F=7+0.4V_F+0.4\cdot0.8V_F=7+0.72V_F$. So $V_F=7/0.28=25$ and $V_L=20$. The careful robot is better in both states, although it gives up 3 euros each time the battery is low.

For more states we let the computer solve the equations. Collect the values in a vector $v_\pi$. Let $r_\pi(s)=\sum_a\pi(a\mid s)R(s,a)$ be the mean reward under the policy, and let the matrix $P_\pi$ contain the transition probabilities under the policy, $P_\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a)$. The Bellman equation becomes

```math
v_\pi=r_\pi+\gamma P_\pi v_\pi\quad\Longrightarrow\quad(I-\gamma P_\pi)v_\pi=r_\pi\quad\Longrightarrow\quad v_\pi=(I-\gamma P_\pi)^{-1}r_\pi,
```

where $I$ is the identity matrix. Does the inverse always exist? Each row of $P_\pi$ contains probabilities that sum to one. So each entry of $P_\pi x$ is an average of the entries of $x$, and the largest entry in size cannot grow. The powers $P_\pi^k$ have the same property, since they are the transition probabilities over $k$ steps. Therefore the terms of the series $I+\gamma P_\pi+\gamma^2P_\pi^2+\cdots$ shrink at least like $\gamma^k$, and the series converges. Multiply its first $m+1$ terms by $I-\gamma P_\pi$. All middle terms cancel, and $I-\gamma^{m+1}P_\pi^{m+1}$ remains, which tends to $I$. So the series is the inverse. It also has a meaning. The entry $(s,s')$ of $(I-\gamma P_\pi)^{-1}$ is the expected discounted number of visits to $s'$ when we start in $s$. The value is the sum over all places of "how often shall I be there" times "what do I earn there".

Solving the system with elimination takes on the order of $\vert\mathcal S\vert^3$ operations. This is fine for thousands of states. For millions of states, or if $P_\pi$ is mostly zeros, the iteration of the next section is better.

### The Bellman operator is a contraction

Instead of solving the equation, we can start from any guess and repeat the right-hand side. Define the **Bellman operator** $T^\pi$, which takes a table $v$ of guesses and returns a new table:

```math
(T^\pi v)(s)=r_\pi(s)+\gamma\sum_{s'}P_\pi(s,s')\thinspace v(s').
```

The true values are a **fixed point**: $T^\pi v_\pi=v_\pi$. Using our own guess of the next value to improve the guess of the present value is called **bootstrapping**. It sounds circular. Why should it lead anywhere? Because the old guess is multiplied by $\gamma$, so its mistakes shrink with each round, while the true rewards enter again and again.

To make this exact, measure the distance of two tables by the largest difference in any state, $\Vert u-v\Vert_\infty=\max_s\vert u(s)-v(s)\vert$. Apply the operator to both tables. The rewards cancel:

```math
\begin{aligned}
|(T^\pi u)(s)-(T^\pi v)(s)|
&=\gamma\left|\sum_{s'}P_\pi(s,s')\big(u(s')-v(s')\big)\right|\\
&\le\gamma\sum_{s'}P_\pi(s,s')|u(s')-v(s')|\\
&\le\gamma\|u-v\|_\infty.
\end{aligned}
```

The first step uses the definition. The second says that the size of a sum is at most the sum of the sizes. The third replaces every difference by the largest one and uses that the probabilities sum to one. An operator that shrinks all distances by a factor $\gamma<1$ is called a **contraction**.

Three conclusions follow. There is only one fixed point, because two fixed points $u$ and $v$ would satisfy $\Vert u-v\Vert_\infty\le\gamma\Vert u-v\Vert_\infty$, which forces their distance to be zero. The iteration $v_{k+1}=T^\pi v_k$ converges from every start, because $\Vert v_{k+1}-v_\pi\Vert_\infty=\Vert T^\pi v_k-T^\pi v_\pi\Vert_\infty\le\gamma\Vert v_k-v_\pi\Vert_\infty$. And the error after $k$ rounds is at most $\gamma^k$ times the first error.

This bound contains the unknown $v_\pi$. When may we stop in practice? Suppose the last round changed no entry by more than $\epsilon$. The next round changes at most $\gamma\epsilon$, the one after that $\gamma^2\epsilon$, and so on. The remaining way to the limit is at most the sum of these steps:

```math
\Vert v_{k+1}-v_\pi\Vert_\infty\le\gamma\epsilon+\gamma^2\epsilon+\cdots=\frac{\gamma\epsilon}{1-\gamma}.
```

With $\gamma=0.99$ the factor is 99. A program that stops when the change is below 0.01 may still be wrong by almost 1. This is a common mistake.

**Quick exercise.** One state has one action. It always stays in the same state and pays reward 2. Use $\gamma=1/2$. Find the exact value and the first two updates from a zero guess.

**Solution.** The equation is $v=2+v/2$, so $v=4$. From zero the updates give 2 and 3. After the second update the observed change is 1. The stopping bound gives $(1/2)\cdot1/(1-1/2)=1$, equal to the true error $4-3$ in this example.

### Policy improvement and optimality

Knowing the value of a policy helps us to find a better one. The bold robot has $V_F=15$ and $V_L=5$. What if it charged *once* when the battery is low, and then went on boldly? The action value is $Q(L,\text{charge})=0+0.8\cdot15=12$. This is more than 5, so charging once is better. Then charging every time should be better still. The next theorem confirms it.

A policy that chooses in each state an action with the largest value $Q^\pi(s,a)$ is called **greedy** with respect to $Q^\pi$.

**Policy improvement theorem.** If $Q^\pi(s,\pi'(s))\ge V^\pi(s)$ for all $s$, then $V^{\pi'}(s)\ge V^\pi(s)$ for all $s$.

*Proof.* The assumption says $V^\pi(s)\le R(s,\pi'(s))+\gamma\sum_{s'}P(s'\mid s,\pi'(s))V^\pi(s')$. The right side is the Bellman operator of the new policy, applied to the old values. So the assumption is $V^\pi\le T^{\pi'}V^\pi$ in every state. The operator $T^{\pi'}$ keeps such an order: if $u\le v$ everywhere, then $T^{\pi'}u\le T^{\pi'}v$, because it only takes averages with nonnegative weights and adds the same reward. Apply it to both sides again and again:

```math
V^\pi\le T^{\pi'}V^\pi\le(T^{\pi'})^2V^\pi\le\cdots\longrightarrow V^{\pi'}.
```

The limit is $V^{\pi'}$ by the contraction. $\square$

The $k$-th member of this chain has a meaning: follow the new policy for $k$ steps and the old one afterwards. Each further step under the new policy cannot hurt.

For the robot, the greedy policy after the bold one charges at low battery. This is the careful policy, with the values 25 and 20. Improve once more: at full battery, delivering gives 25 and charging gives $0.8\cdot25=20$. At low battery, charging gives 20 and delivering gives $3+0.4\cdot20=11$. The careful policy is greedy with respect to its own values. Nothing changes any more.

What does it mean if the greedy step changes nothing? Then the value of the policy equals the largest action value in every state. This is the **Bellman optimality equation**. We write $V^\ast$ and $Q^\ast$ for its solutions:

```math
\begin{aligned}
V^\ast(s)&=\max_a\Big[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\ast(s')\Big],\\
Q^\ast(s,a)&=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q^\ast(s',a').
\end{aligned}
```

The right side of the first line defines the **optimality operator** $T^\ast$. It is a contraction too. The only new step is that a maximum cannot differ more than its arguments do:

```math
\Big|\max_af(a)-\max_ag(a)\Big|\le\max_a|f(a)-g(a)|.
```

To see this, let $a_1$ be the best action for $f$, and suppose $f$ has the larger maximum. Then $\max f-\max g\le f(a_1)-g(a_1)$, because $\max g$ is at least $g(a_1)$. With this, the calculation of the last section goes through for each action, and $T^\ast$ has exactly one fixed point $V^\ast$. The section "Deterministic optimal policies exist" proves that no policy at all, even a random one or one with a memory, has a larger value, and that a deterministic policy reaches it.

There is a practical difference between the two functions. Whoever knows $Q^\ast$ can act: in each state take the action with the largest number. Whoever knows only $V^\ast$ needs $P$ and $R$ as well, to look one step ahead. This is why methods that learn without a model, such as Q-learning (Chapter 28), learn $Q$ and not $V$.

The idea behind these equations is Bellman's *principle of optimality*. Whatever the first decisions were, the remaining decisions of an optimal plan must be optimal for the state that has been reached. Otherwise we could replace them and improve the whole plan.

**The discount decides.** At low battery the careful plan gives $\gamma V_F$ and the gamble gives $3+\frac12\gamma V_L$. With $V_F=7/((1-\gamma)(1+\gamma/2))$ and $V_L=\gamma V_F$ from the Bellman equations, both are equal when $2\gamma^2-8.5\gamma+3=0$, so at $\gamma\approx0.388$. Below this discount the robot should gamble, above it should charge. So $\gamma$ is not a technical detail. It is part of the statement of what we want.

## Dynamic programming

Dynamic programming means: the model $P$ and $R$ is known, and we calculate values and policies from it. No experience is needed. Each update looks at *all* possible next states and averages over them. This is called a full or expected backup. In the learning methods later in the chapter, one sampled next state takes its place.

### Four algorithms from one equation

**Policy evaluation** repeats $v\leftarrow T^\pi v$ until the changes are small, or solves the linear system directly. It calculates how good a given policy is.

**Policy iteration** (Howard, 1960) alternates two steps. It evaluates the current policy completely, and then it makes the policy greedy. By the improvement theorem the values never fall. If the policy is not yet optimal, the value of some state really grows, so no policy can appear twice. There are only finitely many deterministic policies, hence the procedure stops, and it stops at an optimal one. For the robot we have just done it by hand: bold, careful, done.

**Value iteration** repeats $v\leftarrow T^\ast v$. It does not evaluate any policy to the end. In each round it takes the best action according to the present, unfinished values. For the robot, starting from zero:

| round | $V_F$ | $V_L$ | best action at low battery | largest error |
|---:|---:|---:|---|---:|
| 0 | 0 | 0 | | 25 |
| 1 | 7 | 3 | deliver | 18 |
| 2 | 11 | 5.6 | charge | 14.4 |
| 3 | 13.64 | 8.8 | charge | 11.36 |
| 4 | 15.98 | 10.91 | charge | 9.09 |

*By hand, round 2.* At full battery $7+0.4\cdot7+0.4\cdot3=11$. At low battery delivering gives $3+0.4\cdot3=4.2$ and charging gives $0.8\cdot7=5.6$, so charging wins. The table shows something typical. The right policy appears in round 2, while the values are still far from 25 and 20. The policy only needs the right order of the actions, and the order is often settled long before the numbers are.

**Modified policy iteration** lies between the two. After each greedy step it makes $m$ rounds of evaluation. With $m=1$ this is value iteration, with $m\to\infty$ it is policy iteration. A moderate $m$ is often the fastest choice for large problems, because a round of evaluation looks at one action per state, while a greedy step looks at all of them.

The states need not be updated all at once. *Asynchronous* methods update one state at a time, in any order, and use the newest numbers immediately. They converge as long as no state is forgotten forever, because each single update still pulls its entry closer to the truth. The order matters for the speed. **Prioritized sweeping** updates first the states whose successors have just changed a lot.

```python
# The battery robot: exact values, value iteration and policy iteration.
import numpy as np
F, L, END = 0, 1, 2                      # full battery, low battery, episode over
DELIVER, CHARGE = 0, 1
GAMMA = 0.8
P = np.zeros((3, 2, 3))                  # P[s, a, s2]: transition probability
R = np.zeros((3, 2))                     # R[s, a]: expected reward
P[F, DELIVER, [F, L]] = 0.5
P[F, CHARGE, F] = 1
P[L, DELIVER, [L, END]] = 0.5
P[L, CHARGE, F] = 1
P[END, :, END] = 1                       # the end returns to itself with reward 0
R[F, DELIVER] = 7
R[L, DELIVER] = 0.5 * 7 + 0.5 * (-1)

def evaluate(policy, gamma=GAMMA):
    """Solve v = r + gamma P v for a deterministic policy (one action per state)."""
    s = np.arange(3)
    return np.linalg.solve(np.eye(3) - gamma * P[s, policy], R[s, policy])

def q_values(v, gamma=GAMMA):
    return R + gamma * P @ v

names = {DELIVER: "deliver", CHARGE: "charge"}
for a_full in (DELIVER, CHARGE):
    for a_low in (DELIVER, CHARGE):
        v = evaluate([a_full, a_low, 0])
        print("full: %-7s low: %-7s values %5.2f %5.2f"
              % (names[a_full], names[a_low], v[F] + 0.0, v[L] + 0.0))

v, best = np.zeros(3), evaluate([DELIVER, CHARGE, 0])
for k in range(1, 6):
    q = q_values(v)
    v = q.max(1)
    print("sweep %d: v = %s, greedy at low: %-7s error %.3f"
          % (k, np.round(v[:2], 3), names[q[L].argmax()], abs(v - best).max()))

policy = np.array([DELIVER, DELIVER, 0])
while True:
    q = q_values(evaluate(policy))
    print("policy iteration: Q(low, .) =", np.round(q[L], 2))
    if (q.argmax(1) == policy).all():
        break
    policy = q.argmax(1)

for gamma in (0.38, 0.39):               # around the point where the plan changes
    values = [evaluate([DELIVER, a, 0], gamma)[L] for a in (DELIVER, CHARGE)]
    print("discount %.2f: best action at low battery is %s"
          % (gamma, names[int(np.argmax(values))]))
```

The first four lines evaluate all deterministic policies. Careful behaviour, with 25 and 20, wins. The sweeps repeat the table above. Policy iteration needs one improvement and one check. The last two lines confirm the change of the best plan between $\gamma=0.38$ and $\gamma=0.39$. The later programs of this chapter use the arrays and functions defined here.

### Generalized policy iteration

All these methods have two processes that work on each other. One makes the values fit the policy. The other makes the policy greedy for the values. Each disturbs the other: a new policy has different values, and new values suggest a different policy. Both come to rest together only when the policy is greedy for its own values, and then the optimality equation holds. This pattern is called **generalized policy iteration**. Almost every method of reinforcement learning is of this kind, from SARSA (Chapter 28) to actor-critic methods and PPO (Chapter 29). They replace the exact evaluation by samples and neural networks, and the greedy step by a cautious step.

### Error after $k$ value-iteration steps

Because $T^\ast$ is a contraction, $\Vert v_k-v^\ast\Vert_\infty\le\gamma^k\Vert v_0-v^\ast\Vert_\infty$. We usually want more than good numbers, namely a good policy. If we act greedily with respect to $v_k$, the loss compared with the optimal policy is at most $\frac{2\gamma}{1-\gamma}\Vert v_k-v^\ast\Vert_\infty$. This is proved below in "Theory in depth".

How long does it take? We want $\gamma^k$ to be some small number $\eta$, so $k=\ln(1/\eta)/\ln(1/\gamma)$. For $\gamma$ near 1, $\ln(1/\gamma)$ is close to $1-\gamma$, so the number of rounds grows like the effective horizon $1/(1-\gamma)$. There is an intuitive reason. In one round a reward moves back by one step. A reward that lies 100 steps ahead cannot influence the start before round 100.

### Reward design

The reward is the only place where we tell the agent what we want. Three changes are common, and it is worth knowing which of them are harmless.

**Adding a constant.** Add $c$ to every reward of a continuing task. Every return grows by $c+\gamma c+\gamma^2c+\cdots=c/(1-\gamma)$, for every policy alike. The best policy stays the same. In a task with an end this is no longer true. A longer episode now collects more constants. With a positive constant the agent likes to stay alive, with a negative one it hurries to finish. In our example, add 20 to every reward but let the street end the job as before. Then the careful robot, which never ends, gains even more compared with the bold one. If we subtract 20 instead, stopping in the street becomes attractive.

**Multiplying by a positive number.** This multiplies all values and changes no comparison. It does change the size of the targets of a neural network, and with it the effective learning rate. The section on practice returns to this.

**Adding hints: potential-based shaping.** Suppose the goal is far away and the agent rarely finds it. We would like to reward progress. A careless bonus is dangerous: an agent that gets a point for each step toward the goal and loses nothing for stepping back can walk in circles and collect points forever. There is a safe form. Choose any function $\Phi(s)$, the *potential*, that says how promising a state looks, and add

```math
F(s,s')=\gamma\Phi(s')-\Phi(s)
```

to the reward of a step from $s$ to $s'$. Along $T$ steps, the added terms sum to

```math
\sum_{t=0}^{T-1}\gamma^t\big(\gamma\Phi(s_{t+1})-\Phi(s_t)\big)=\gamma^T\Phi(s_T)-\Phi(s_0),
```

because each term $\gamma^{t+1}\Phi(s_{t+1})$ appears once with a plus and, in the next step, once with a minus. Whoever walks in a circle gets nothing extra. If the task goes on forever and $\Phi$ is bounded, the first part vanishes. What remains, $-\Phi(s_0)$, depends only on the start and not on the behaviour. So the shaped values are $V^\pi(s)-\Phi(s)$ for every policy, and the order of the policies is unchanged (Ng, Harada and Russell, 1999).

*By hand.* Give the full battery the potential 4 and the low battery 0. For the careful robot the mean shaped reward at full battery is $7+0.8\cdot\frac12\cdot4-4=4.6$. At low battery it is $0+0.8\cdot4-0=3.2$. Solving the Bellman equations with these rewards gives 21 and 20. This is $25-4$ and $20-0$, as promised.

One detail causes real errors. If the episode ends at $s_T$, the term $\gamma^T\Phi(s_T)$ does not vanish. So $\Phi$ must be zero in every true terminal state. Take an episode of one step with two actions, the rewards 1 and 0, and terminal potentials 0 and 2, with $\Phi(s_0)=0$ and $\gamma=0.9$. The shaped rewards are 1 and $0+0.9\cdot2=1.8$, and the worse action wins. [Grześ (2017)](https://kar.kent.ac.uk/60614/) treats this case. What is the ideal potential? If $\Phi=V^\ast$, the shaped problem has the optimal value zero everywhere, and the best action can be read off from the next reward alone. So a rough guess of $V^\ast$ is a good potential.

## Learning from experience: Monte Carlo methods

Usually nobody gives us the table of probabilities. The robot only knows what happened to it. From now on we want to estimate the value of a *given* policy from recorded steps. This task is called **prediction**. Finding a better policy at the same time is called **control** and is the subject of Chapter 28. Data that were produced by the policy we want to judge are **on-policy**. Data of another policy are **off-policy**, and we treat them at the end of this part.

The value is a mean of returns. The most direct idea is therefore to run the policy many times and to average the returns that followed each state. This is a **Monte Carlo** (MC) method. We follow the bold robot. One recorded episode is

| step $t$ | state | reward $r_{t+1}$ | next state | return $G_t$ |
|---:|---|---:|---|---:|
| 0 | full | 7 | low | $7+0.8\cdot6.2=11.96$ |
| 1 | low | 7 | low | $7+0.8\cdot(-1)=6.2$ |
| 2 | low | −1 | end | −1 |

The returns are calculated from the last row upwards, in one pass. The exact values are 15 and 5, so the three returns are quite far away. That is luck, and averaging over many episodes removes it.

We need not store all returns. After the $n$-th return $G$ of a state, the new mean is $V+\frac1n(G-V)$. More generally, with a step size $\alpha$ between 0 and 1,

```math
V(s_t)\leftarrow V(s_t)+\alpha\big(G_t-V(s_t)\big).
```

The bracket is the error of the prediction, and $\alpha$ says how much of it we correct. With $\alpha=1/n$ we get the exact mean. With a constant $\alpha$ the newest returns count most. This is useful when the policy keeps changing, but the estimate never comes completely to rest.

**First visit or every visit?** In the episode above, the low battery appears twice, with the returns 6.2 and −1. *First-visit* MC uses only the first one, 6.2. Its samples from different episodes are independent and have the right mean, so the estimate is **unbiased**: it is right on average. *Every-visit* MC uses both. Several returns of one episode share their later rewards, so they are not independent, and their number is itself random. For a small number of episodes this gives a small bias, which disappears with more data. Such an estimate is called **consistent**. Every-visit MC is simpler, because the program need not remember what it has already seen, and it is the natural form when a network predicts the values.

**Strengths and weaknesses.** The Monte Carlo target is a real return. It does not rest on any other estimate, so it is right on average even when our description of the state is poor. The price is noise. A return contains the luck of all later steps. How much? We can calculate it with a small extension of the Bellman equation. Let $\sigma^2(s)$ be the variance of the return from $s$. Given the first reward and the next state, the return is $r+\gamma G'$. The luck of the first step and the later luck add up:

```math
\sigma^2(s)=\mathrm{Var}\big(r+\gamma V^\pi(s')\big)+\gamma^2\sum_{s'}P_\pi(s,s')\thinspace\sigma^2(s').
```

This is the law of total variance: the variance of the conditional mean plus the mean of the conditional variance. *For the bold robot:* at low battery, $r+0.8V^\pi(s')$ is $7+4=11$ or −1, so its variance is 36. Hence $\sigma_L^2=36+0.64\cdot\frac12\sigma_L^2$, which gives $\sigma_L^2=52.9$. At full battery it is 19 or 11, with variance 16, so $\sigma_F^2=16+0.32\sigma_F^2+0.32\cdot52.9$ and $\sigma_F^2=48.4$. The standard deviation of a single return is about 7, while the value is 15. To know $V_F$ with a standard error of 0.1, we need about $48.4/0.01\approx4{,}840$ episodes.

There is a second weakness. We must wait for the end of the episode before we can learn anything. For the careful robot the end never comes.

Seen as supervised learning, Monte Carlo prediction is a regression with the input $s_t$ and the noisy label $G_t$. If a network makes the prediction, the method minimizes the mean squared error to the returns. This is an ordinary, well-understood problem. Keep it in mind as the honest comparison for everything that follows.

## Temporal-difference learning

### TD(0)

Imagine you drive home and expect to need 30 minutes. After 10 minutes you hit a traffic jam, and now you expect 35 more minutes. You need not wait until you are home to learn that the first estimate was too low. The second estimate already says so. This is the idea of **temporal-difference learning** (TD; Sutton, 1988): learn from the difference between two estimates that follow each other in time.

After one step from $s_t$ we know the reward $r_{t+1}$ and the next state. The Bellman equation says that the value should equal, on average, the reward plus the discounted value of the next state. So we use this as the target. The difference is the **TD error** $\delta_t$:

```math
\delta_t=r_{t+1}+\gamma V(s_{t+1})-V(s_t),\qquad V(s_t)\leftarrow V(s_t)+\alpha\thinspace \delta_t.
```

The name TD(0) will become clear with TD($\lambda$) below. The target contains our own estimate $V(s_{t+1})$, so TD bootstraps, as dynamic programming does. And it uses a sampled next state instead of all of them, as Monte Carlo does.

*By hand.* Let the current table be $V(F)=10$ and $V(L)=4$, and let the value of the end be 0. In the recorded episode, the TD errors are

```math
\delta_0=7+0.8\cdot4-10=0.2,\qquad\delta_1=7+0.8\cdot4-4=6.2,\qquad\delta_2=-1+0-4=-5.
```

With $\alpha=0.1$, the first step changes $V(F)$ from 10 to 10.02. The second changes $V(L)$ from 4 to 4.62. (The third step would then use the new value 4.62. In the examples below we keep the table fixed during the episode, because this makes the comparison of the methods simpler.)

**Why does a wrong target lead to the right answer?** The target $r_{t+1}+\gamma V(s_{t+1})$ is **biased** as long as $V$ is wrong. But look at its mean. Averaged over the random step, it is $r_\pi(s_t)+\gamma\sum_{s'}P_\pi(s_t,s')V(s')=(T^\pi V)(s_t)$. So a TD update is a small, noisy step from $V$ towards $T^\pi V$. We know that $T^\pi V$ is closer to the truth than $V$. The noise is averaged out if the step sizes become small, but not too fast: $\sum_t\alpha_t=\infty$ and $\sum_t\alpha_t^2< \infty$, for example $\alpha=1/n$ at the $n$-th visit. These are the *Robbins–Monro conditions*. For a table of values, with every state visited again and again, TD(0) then converges to $V^\pi$ with probability 1. The section on stochastic approximation gives the reasoning.

### Termination and truncation

A program stops an episode for two very different reasons, and mixing them up is one of the most frequent errors in practice.

**Termination** means that the task itself is over: the robot stands in the street. No reward can follow, so the value of the next state is zero, and the target is just $r_{t+1}$. **Truncation** means that *we* stopped the recording, usually because of a time limit. The world would have gone on. The state in which we stopped has an ordinary value, and the target must still contain $\gamma V(s_{t+1})$.

Take the careful robot, whose true values are 25 and 20, and record episodes of five steps. If we treat the fifth step as the end, we tell the robot that the world stops there. The learned value becomes a mixture of the values with one, two, three, four and five steps to go. In the program of the section "Common errors, tried out on the robot", it falls from 25 to about 14. With positive rewards the values become too low, with negative rewards too high. In both cases they are pulled towards zero.

Is the time limit ever a true end? Yes, if it belongs to the task: a football match, an exam, a robot that must finish before a deadline. Then the remaining time matters for good decisions, so it must be part of the state. Otherwise the same state has different values at different times, and the Markov property fails. Pardo et al. (2018) work out both cases: put the remaining time into the input if the limit is real, and bootstrap at the end of the recording if it is only a convenience. The library Gymnasium returns two separate flags, `terminated` and `truncated`, for this reason.

### TD versus Monte Carlo

Let us compare. **Monte Carlo** uses the full return. It is unbiased, noisy, must wait for the end, and does not need the Markov property. **TD(0)** uses one reward and one estimate. It is biased as long as the estimate is wrong, has less noise, learns after each step, works in tasks without an end, and trusts that the state is a complete description.

The last point deserves care, because it explains when each method wins. Suppose we have a fixed set of episodes and repeat the updates over them until nothing changes. This is called *batch* training. Batch Monte Carlo then gives each state the mean of the returns that were seen from it. This is the best fit to the recorded returns. Batch TD gives something else. It gives the exact values of the Markov process that we would estimate from the data by counting transitions and averaging rewards. This is called the **certainty-equivalence** estimate: we calculate as if the estimated model were certainly right. We show this with eight episodes in the section "Batch TD and batch Monte Carlo disagree on the same data".

If the state is Markov, TD can combine pieces of different episodes. Two episodes that meet in one state share everything that is known about the future from there. If the state is not Markov, this sharing mixes futures that should be kept apart, and the error does not disappear with more data.

### $n$-step returns

There is a whole family between the two extremes. Use $n$ real rewards, and only then the estimate:

```math
G_t^{(n)}=r_{t+1}+\gamma r_{t+2}+\cdots+\gamma^{n-1}r_{t+n}+\gamma^nV(s_{t+n}).
```

With $n=1$ this is the TD target. If $n$ reaches the end of the episode, it is the Monte Carlo return, because the value after the end is zero.

*By hand,* for step 0 of the episode with the table $(10,4)$: one step gives $7+0.8\cdot4=10.2$. Two steps give $7+0.8\cdot7+0.64\cdot4=15.16$. Three steps reach the end and give 11.96.

What does $n$ change? The estimate is multiplied by $\gamma^n$. The mean of the $n$-step target is $(T^\pi)^nV$, so its error is at most $\gamma^n\Vert V-V^\pi\Vert_\infty$. The bias shrinks with $n$. Also, a surprising reward changes the values of $n$ earlier states at once and not only the last one. On the other side, each further reward adds its own noise, and the update has to wait $n$ steps.

For the robot we can calculate both sides exactly. The mean follows from repeating the Bellman operator. For the spread we also carry the mean square along, with the same kind of recursion.

```python
# Exact mean and spread of n-step targets at full battery, for two critics.
import numpy as np
# Bold plan: from each state two equally likely outcomes (reward, next state).
OUTCOMES = {F: ((7.0, F), (7.0, L)), L: ((7.0, L), (-1.0, END))}

def target_moments(critic, n):
    """Mean and standard deviation of the n-step target from full battery."""
    mean, square = np.array(critic), np.array(critic) ** 2      # n = 0: V itself
    for _ in range(n):
        m, q = np.zeros(3), np.zeros(3)
        for s, both in OUTCOMES.items():
            for r, s2 in both:
                m[s] += 0.5 * (r + GAMMA * mean[s2])
                q[s] += 0.5 * (r * r + 2 * r * GAMMA * mean[s2]
                               + GAMMA ** 2 * square[s2])
        mean, square = m, q
    return mean[F], np.sqrt(square[F] - mean[F] ** 2)

for name, critic in (("poor critic", [5.0, 0.0, 0.0]), ("good critic", [14, 4.5, 0])):
    print(name, critic[:2])
    for n in (1, 2, 3, 5, 10, 60):
        m, sd = target_moments(critic, n)
        print("  n=%2d: bias %6.2f, spread %.2f, error %.2f"
              % (n, m - 15, sd, np.hypot(m - 15, sd)))
```

The program compares a poor critic, which believes the values are 5 and 0, with a good one, 14 and 4.5. (An estimate of the values that serves another method is called a **critic**.) "Error" is the root of squared bias plus variance.

| critic | $n=1$ | 2 | 3 | 5 | 10 | full return |
|---|---:|---:|---:|---:|---:|---:|
| poor: bias | −6.00 | −3.20 | −1.60 | −0.36 | −0.01 | 0 |
| poor: spread | 2.00 | 3.49 | 4.84 | 6.33 | 6.94 | 6.96 |
| poor: error | 6.32 | 4.73 | 5.10 | 6.34 | 6.94 | 6.96 |
| good: error | 3.85 | 5.50 | 6.29 | 6.83 | 6.96 | 6.96 |

With the poor critic, $n=2$ is best. With the good critic, $n=1$ is best. So there is no best $n$ for a task. It depends on how good the critic is at the moment, and the critic changes during training. One more point is easy to overlook. This table describes a *single* target. When many targets are averaged, the variance falls with their number and the bias does not. With much data per update, longer returns are therefore more attractive than the last line suggests.

In a program, $n$-step returns are calculated from a small buffer with the last $n$ steps. The sum must stop at the first end of an episode. At a true end no value is added, at a truncation the value of the last state is added.

### TD($\lambda$) and eligibility traces

Instead of choosing one $n$ we can mix all of them. The **$\lambda$-return** gives the $n$-step return the weight $(1-\lambda)\lambda^{n-1}$, with a number $\lambda$ between 0 and 1:

```math
G_t^\lambda=(1-\lambda)\sum_{n=1}^\infty\lambda^{n-1}G_t^{(n)}.
```

The weights fall by the factor $\lambda$ from one $n$ to the next, and they sum to $(1-\lambda)(1+\lambda+\lambda^2+\cdots)=1$. If the episode ends at time $T$, all returns with $n\ge T-t$ are equal to the full return. Together they get the rest of the weight, $\lambda^{T-t-1}$. For $\lambda=0$ only the one-step return remains, which explains the name TD(0). For $\lambda=1$ only the full return remains, so TD(1) corresponds to Monte Carlo.

*By hand,* with $\lambda=0.5$, for step 0 of the episode: the weights are 0.5, 0.25 and the rest 0.25. So $G_0^\lambda=0.5\cdot10.2+0.25\cdot15.16+0.25\cdot11.96=11.88$.

**A sum of TD errors.** The mixture has a much simpler form. Start from the definition and separate the first reward, which is contained in all $n$-step returns. After it, with weight $1-\lambda$ we stop and use $V(s_{t+1})$; with weight $\lambda$ we continue with the same mixture one step later. This gives a recursion:

```math
G_t^\lambda=r_{t+1}+\gamma\big[(1-\lambda)V(s_{t+1})+\lambda G_{t+1}^\lambda\big].
```

Subtract $V(s_t)$, and write the bracket as $V(s_{t+1})+\lambda(G_{t+1}^\lambda-V(s_{t+1}))$. Then

```math
G_t^\lambda-V(s_t)=\delta_t+\gamma\lambda\big(G_{t+1}^\lambda-V(s_{t+1})\big)=\delta_t+\gamma\lambda\thinspace\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots
```

The last step inserts the equation into itself. *By hand:* $\gamma\lambda=0.4$, and $0.2+0.4\cdot6.2+0.16\cdot(-5)=1.88$. This equals $11.88-10$, as it must.

**The backward view.** The formula needs future TD errors. An agent that learns while it acts does not have them. We can turn the calculation around. Instead of asking at time $t$ which later errors belong to the state $s_t$, we ask at each new error which *earlier* states it belongs to. The error $\delta_t$ belongs to the state visited $k$ steps ago with the weight $(\gamma\lambda)^k$. A memory for each state keeps track of these weights. It is called the **eligibility trace** $e(s)$:

```math
e_t(s)=\gamma\lambda\thinspace e_{t-1}(s)+\mathbf 1[s=s_t],\qquad V(s)\leftarrow V(s)+\alpha\thinspace \delta_t\thinspace e_t(s)\ \ \text{for all }s.
```

The symbol $\mathbf 1[s=s_t]$ is 1 for the current state and 0 for all others. In words: every state fades by $\gamma\lambda$ at each step, and the present state gets one more point. When something unexpected happens, all recently visited states share the news, the most recent ones most.

**Both views give the same total.** Keep $V$ fixed during the episode and add up all changes of one state $s$. In the backward view the trace at time $t$ is $e_t(s)=\sum_{k\le t}(\gamma\lambda)^{t-k}\mathbf 1[s_k=s]$. Insert this and exchange the order of the two sums:

```math
\sum_t\delta_t\thinspace e_t(s)=\sum_k\mathbf 1[s_k=s]\sum_{t\ge k}(\gamma\lambda)^{t-k}\delta_t=\sum_k\mathbf 1[s_k=s]\big(G_k^\lambda-V(s_k)\big).
```

The right side is the sum of the forward corrections. *By hand,* for the low battery: the forward corrections are 4.2 at step 1 and −5 at step 2, together −0.8. In the backward view, the trace of the low battery is 0, then 1, then $0.4+1=1.4$. The sum is $6.2\cdot1+(-5)\cdot1.4=-0.8$.

```python
# One episode, all targets: Monte Carlo, n-step, lambda-return, GAE, traces.
import numpy as np

def lambda_returns(rewards, next_values, terminated, gamma, lam):
    """Backward recursion: G = r + gamma ((1 - lam) V(s') + lam G')."""
    G = np.zeros(len(rewards))
    later = next_values[-1]              # after the last stored step: only V is known
    for t in reversed(range(len(rewards))):
        future = (1 - lam) * next_values[t] + lam * later
        G[t] = rewards[t] + gamma * (0.0 if terminated[t] else future)
        later = G[t]
    return G

def n_step_returns(rewards, next_values, terminated, gamma, n):
    """Sum of up to n rewards, then the value of the state reached."""
    T, G = len(rewards), np.zeros(len(rewards))
    for t in range(T):
        last = min(t + n, T) - 1
        for k in range(t, last + 1):
            G[t] += gamma ** (k - t) * rewards[k]
        if not terminated[last]:
            G[t] += gamma ** (last + 1 - t) * next_values[last]
    return G

V = np.array([10.0, 4.0, 0.0])           # current guess for full, low, end
states, rewards = np.array([0, 1, 1]), np.array([7.0, 7.0, -1.0])
after, ended = np.array([1, 1, 2]), np.array([False, False, True])
g = 0.8
for n in (1, 2, 3):
    print("%d-step targets:" % n, n_step_returns(rewards, V[after], ended, g, n))
target = lambda_returns(rewards, V[after], ended, g, 0.5)
delta = rewards + g * V[after] - V[states]
print("lambda-returns: ", target, " TD errors:", delta)
gae = [sum((g * 0.5) ** l * delta[t + l] for l in range(3 - t)) for t in range(3)]
print("GAE:            ", np.array(gae))
assert np.allclose(gae, target - V[states])

# Forward view and backward view: the same total change of the table.
forward, backward, trace = np.zeros(3), np.zeros(3), np.zeros(3)
for t in range(3):
    forward[states[t]] += target[t] - V[states[t]]
    trace *= g * 0.5
    trace[states[t]] += 1
    backward += delta[t] * trace
print("forward view: ", forward[:2], " backward view:", backward[:2])
assert np.allclose(forward, backward)
```

The program prints all numbers of this section and checks the equality. If $V$ is changed after each step, as an online learner does, the two views are no longer exactly equal, because the later TD errors are calculated with a changed table. For small step sizes the difference is small. *True online* TD($\lambda$) (van Seijen et al., 2016) adds a correction that restores the exact equality at every moment.

If a function with parameters $\theta$ predicts the values, the trace has one entry per parameter, $e_t=\gamma\lambda e_{t-1}+\nabla_\theta V_\theta(s_t)$. A trace needs memory for one copy of the parameters, however long the episode is, while the forward view must store the episode. Deep reinforcement learning mostly uses the forward view, since stored batches fit well to modern hardware.

### An honest experiment: is TD better than Monte Carlo?

Textbooks say that TD is usually better than Monte Carlo when both see the same data. Let us test this in three small worlds, with many random data sets. All have nine states and no discount.

In the *walk*, a person starts in the middle of nine places and goes left or right with equal probability. Leaving on the right brings the reward 1, leaving on the left brings 0. The true values are $0.1,0.2,\ldots,0.9$. The paths cross all the time. In the *fan*, each episode enters one of three corridors at random and goes through its three places. At the end there is a noisy reward, whose mean is 0, 1 or 2, depending on the corridor. Paths from different corridors never meet. In the *cue* world, a sign at the start shows 0 or 1. Then the agent goes through seven places that look the same for both signs. At the end the reward is the number on the sign plus noise. So the places after the sign are not Markov: the sign matters, but the state does not contain it.

We use batch training, which has no step size, so that no tuning can favour a method. Repeated TD($\lambda$) on stored episodes comes to rest when the summed updates are zero. This is a linear system for the table, which the program solves directly.

```python
# Monte Carlo against TD from the same episodes, in three small worlds.
import numpy as np

def walk(rng):
    """Random walk over 9 places; reward 1 for leaving on the right."""
    s, path = 4, []
    while 0 <= s <= 8:
        step = 1 if rng.random() < 0.5 else -1
        path.append((s, float(s + step == 9)))
        s += step
    return path

def fan(rng):
    """Nine private corridors of three places; a noisy reward at the end."""
    c = rng.integers(3)
    return [(3 * c + i, float(i == 2) * (c + rng.normal())) for i in range(3)]

def cue(rng):
    """A sign at the start, then a shared corridor; the sign decides the reward."""
    c = rng.integers(2)
    path = [(c, 0.0)] + [(2 + i, 0.0) for i in range(6)]
    return path + [(8, float(c) + 0.5 * rng.normal())]

TRUE = {"walk": np.arange(1, 10) / 10,
        "fan": np.repeat(np.arange(3.0), 3),
        "cue": np.array([0, 1] + [0.5] * 7)}

def batch_values(episodes, lam):
    """Fixed point of repeated TD(lambda) on the stored episodes (no discount)."""
    A, b, seen = np.zeros((9, 9)), np.zeros(9), np.zeros(9, bool)
    for path in episodes:
        trace = np.zeros(9)
        for i, (s, r) in enumerate(path):
            trace *= lam
            trace[s] += 1
            A[:, s] += trace
            if i + 1 < len(path):
                A[:, path[i + 1][0]] -= trace
            b += trace * r
            seen[s] = True
    v = np.full(9, np.nan)
    keep = np.flatnonzero(seen)
    v[keep] = np.linalg.solve(A[np.ix_(keep, keep)], b[keep])
    return v

LAMBDAS = (0.0, 0.5, 0.9, 1.0)
table = {}
for name, world in (("walk", walk), ("fan", fan), ("cue", cue)):
    for n in (10, 100, 1000):
        err = []
        for seed in range(200 if n < 1000 else 40):
            rng = np.random.default_rng([seed, n])
            eps = [world(rng) for _ in range(n)]
            v = [batch_values(eps, lam) - TRUE[name] for lam in LAMBDAS]
            err.append(np.nanmean(np.square(v), axis=1))
        err = np.array(err)
        table[name, n] = np.sqrt(err.mean(0))
        # Paired comparison: the difference of squared errors on the same data.
        gap = err[:, 3] - err[:, 0]
        noise = gap.std(ddof=1) / np.sqrt(len(gap))
        assert name == "fan" or abs(gap.mean()) > 4 * noise
        assert name != "fan" or abs(gap).max() < 1e-12
        print("%-4s %4d episodes: error for lambda 0, .5, .9, 1:" % (name, n),
              " ".join("%.3f" % x for x in table[name, n]))
```

| world | episodes | $\lambda=0$ (TD) | 0.5 | 0.9 | $\lambda=1$ (MC) |
|---|---:|---:|---:|---:|---:|
| walk | 10 | 0.125 | 0.127 | 0.142 | 0.194 |
| walk | 100 | 0.042 | 0.042 | 0.047 | 0.067 |
| walk | 1,000 | 0.011 | 0.012 | 0.013 | 0.021 |
| fan | 10 | 0.610 | 0.610 | 0.610 | 0.610 |
| fan | 100 | 0.165 | 0.165 | 0.165 | 0.165 |
| fan | 1,000 | 0.055 | 0.055 | 0.055 | 0.055 |
| cue | 10 | 0.316 | 0.314 | 0.240 | 0.214 |
| cue | 100 | 0.245 | 0.243 | 0.139 | 0.067 |
| cue | 1,000 | 0.237 | 0.235 | 0.124 | 0.022 |

The numbers are root-mean-square errors over the visited states, averaged over 200 data sets (40 for 1,000 episodes). There are three worlds and three answers. In the walk TD clearly wins, and the ratio of the squared errors, between 0.3 and 0.42, says that it needs roughly a third of the episodes for the same accuracy. In the fan, both methods give *exactly* the same table. The reason is simple. A middle place of a corridor is entered from one place only, so TD has nothing to share between episodes, and the certainty-equivalent model returns just the average of the observed ends. In the cue world Monte Carlo wins, and its lead grows with the data. TD tells both signs the mean value 0.5, because the first shared place has that value. More data do not help; the error of TD stops near 0.24.

So the usual sentence needs a condition. TD gains when different paths meet in the same state *and* the state is Markov. Without meetings it gains nothing. Without the Markov property it loses. Cheikhi and Russo (2023) analyse the first condition for Markov chains and also report that the gain can be enormous or absent, depending on the structure. Here is the consequence for deep networks. In a space of images, two episodes almost never reach exactly the same state. Whether TD gains then depends on what the network treats as similar. Bortkiewicz et al. (2025) report that in their experiments with function approximation Monte Carlo methods could also combine pieces of experience, that TD was slightly better at it, and that the gap was much smaller than the gap between small and large networks. Amiranashvili et al. (2018) found that Monte Carlo with a finite horizon was not inferior to TD in their deep-learning tests.

**And the best $\lambda$ when learning online?** An online learner makes one pass and needs a step size. The next program runs TD($\lambda$) on the walk. For each $\lambda$, the step size is chosen on one set of random runs, and the error is measured on another. The initial table is either 0.5 everywhere, which is a good guess, or 0 everywhere.

```python
# Online TD(lambda) on the walk: many runs side by side, the step size tuned fairly.
import numpy as np

def online_error(lam, alpha, start, budgets, runs, seed):
    """Root-mean-square error of 9 values after each budget of episodes."""
    rng = np.random.default_rng(seed)
    truth, row = np.arange(1, 10) / 10, np.arange(runs)
    V, out = np.full((runs, 11), float(start)), []
    V[:, [0, 10]] = 0.0                           # both ends are terminal
    for episode in range(1, max(budgets) + 1):
        s, live = np.full(runs, 5), np.ones(runs, bool)
        trace = np.zeros((runs, 11))
        while live.any():
            s2 = np.where(live, s + rng.choice([-1, 1], runs), s)
            delta = ((s2 == 10) + V[row, s2] - V[row, s]) * live
            trace *= lam
            trace[row, s] += live
            V += alpha * delta[:, None] * trace * live[:, None]
            live &= (s2 > 0) & (s2 < 10)
            s = s2
        if episode in budgets:
            out.append(((V[:, 1:10] - truth) ** 2).mean(1))
    return np.sqrt(np.array(out))                 # shape: budgets x runs

GRID = (0.01, 0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
BUDGETS = (10, 100)
best = {}
for start in (0.5, 0.0):
    for lam in (0.0, 0.5, 0.8, 0.95, 1.0):
        # The step is chosen on seed 1; the error is reported on seed 2.
        with np.errstate(all="ignore"):           # too large steps may diverge
            tune = [online_error(lam, a, start, BUDGETS, 100, 1).mean(1)
                    for a in GRID]
        for b, budget in enumerate(BUDGETS):
            alpha = GRID[int(np.nanargmin(np.array(tune)[:, b]))]
            e = online_error(lam, alpha, start, BUDGETS, 400, 2)[b]
            best[start, budget, lam] = (alpha, e.mean(), e.std() / 20)
for (start, budget, lam), (a, m, se) in sorted(best.items(), reverse=True):
    print("start %.1f, %3d episodes, lambda %.2f: best step %.3f, error %.4f +- %.4f"
          % (start, budget, lam, a, m, se))
```

| start table | episodes | $\lambda=0$ | 0.5 | 0.8 | 0.95 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 10 | **0.072** | 0.088 | 0.107 | 0.155 | 0.208 |
| 0.5 | 100 | **0.042** | 0.052 | 0.046 | 0.072 | 0.101 |
| 0 | 10 | 0.243 | **0.178** | 0.185 | 0.208 | 0.295 |
| 0 | 100 | 0.076 | **0.063** | 0.079 | 0.076 | 0.122 |

The standard errors lie between 0.0005 and 0.007. The popular statement "a middle $\lambda$ is best" is true here only for the poor start. With a zero table, one-step TD has to carry the news from the right end back one place at a time, and longer returns do this faster. With a good start there is little to carry, and TD(0) wins in both rows. The best step sizes range from 0.01 to 0.8. A comparison of two values of $\lambda$ with one common step size would mostly compare how well this step fits each of them. We tested one small world. The lesson is about how to compare, not about which $\lambda$ to use elsewhere.

### Semi-gradient TD with function approximation

A real robot has too many states for a table. We then use a function $V_\theta$ with parameters $\theta$, for example a network, and want its prediction to come close to the target. If the target $U$ were a fixed number, we would minimize $\frac12(U-V_\theta(s))^2$. A gradient step with step size $\alpha$ is $\theta\leftarrow\theta+\alpha(U-V_\theta(s))\nabla_\theta V_\theta(s)$. TD uses this formula with $U=r_{t+1}+\gamma V_\theta(s_{t+1})$ and pretends that $U$ is a constant:

```math
\theta\leftarrow\theta+\alpha\thinspace\delta_t\thinspace\nabla_\theta V_\theta(s_t).
```

This is called a **semi-gradient**, because only half of the dependence on $\theta$ is differentiated. In PyTorch it means that the target is calculated inside `torch.no_grad()`.

Why not differentiate the target as well? First, it would change the meaning. The full gradient would also move the *later* prediction towards the *earlier* one. But the information flows from later to earlier: after one more step we know more. Second, there is a statistical trap. Suppose we want to minimize the squared **Bellman error** of a state $s$. Let $m_\theta(s)=\mathbb E[U\mid s]$ be the mean target. The error to minimize is $(m_\theta(s)-V_\theta(s))^2$, and its gradient is twice

```math
(m_\theta(s)-V_\theta(s))\thinspace(\nabla_\theta m_\theta(s)-\nabla_\theta V_\theta(s)).
```

Both factors contain a mean over the next state. If we put the same sampled next state into both, the mean of the product is not the product of the means. Their covariance is added. What do we really minimize then? For any random target, $\mathbb E[(U-V_\theta)^2\mid s]=(m_\theta-V_\theta)^2+\mathrm{Var}(U\mid s)$. If $U$ depends on $\theta$, the second part is not a constant. The method also lowers the variance of its own targets, and it does so by making the values of possible next states equal, whether they are equal or not.

*By hand.* From state A one goes to B or C with probability $1/2$ each, with reward 0. B always pays 1, C always pays −1, and both end. The true values are 0, 1, −1, with $\gamma=1$. Suppose we minimize the mean squared TD error over all transitions, with the values $V_A=0$, $V_B=x$ and $V_C=-x$. The transitions from A give $x^2$ on average. Those from B and C give $(1-x)^2$. The sum is smallest at $x=1/2$. So this method learns $\frac12$ and $-\frac12$ where the truth is 1 and −1, although a table could represent the truth. To get rid of the extra term we would need two independent next states for the same state. A simulator can deliver them, the real world cannot. This is the **double-sampling problem**.

So TD follows no gradient of a fixed error. Does it converge? If the prediction is linear in the parameters and the data are on-policy, yes, and the section "Linear TD converges to a projected fixed point" shows where to. With off-policy data or a nonlinear function it can diverge, as "A two-state off-policy divergence" shows. In deep learning practice, a critic is trained by regression onto stored targets, for example $\lambda$-returns, which are recalculated from time to time. This is semi-gradient TD in the clothes of supervised learning.

### Generalized advantage estimation

Policy-gradient methods (Chapter 29) make good actions more likely and bad ones less likely. "Good" is measured by the advantage, so they need an estimate $\hat A_t$ of $A^\pi(s_t,a_t)$ for each step of a recorded piece of experience, called a **rollout**.

We can build it from what we have. The $n$-step return minus the present prediction is an estimate of the advantage. As a sum of TD errors it is $\hat A_t^{(n)}=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}$. To see this, write out the sum. The term $\gamma^{l+1}V(s_{t+l+1})$ of one TD error cancels the term $-\gamma^{l+1}V(s_{t+l+1})$ of the next. Only $-V(s_t)$, the rewards and the last value $\gamma^nV(s_{t+n})$ remain, and this is $G_t^{(n)}-V(s_t)$.

**Generalized advantage estimation** (GAE; Schulman et al., 2016) mixes these estimates with the weights $(1-\lambda)\lambda^{n-1}$. To find the sum, ask how often the error $\delta_{t+l}$ appears. It is contained in all estimates with $n>l$. Their weights sum to $(1-\lambda)(\lambda^l+\lambda^{l+1}+\cdots)=\lambda^l$. Together with its own factor $\gamma^l$ this gives

```math
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^\infty(\gamma\lambda)^l\delta_{t+l}.
```

So GAE is the $\lambda$-return minus the prediction, $\hat A_t=G_t^\lambda-V(s_t)$. In our episode with $\lambda=0.5$ the advantages are 1.88, 4.2 and −5. (Sometimes GAE is called a "geometric mean" of the estimates. It is an ordinary weighted average, whose weights form a geometric series.)

With $\lambda=0$ the advantage is the one-step TD error: little noise, but it is only as good as the critic. With $\lambda=1$ it is the full return minus the prediction. There the critic serves only as a baseline that lowers the noise, and its mistakes cause no bias in the policy gradient. The usual value 0.95 lies near this end.

**Ends of episodes.** Rollouts are stored in arrays, one episode after the other. For each step we need two flags, because there are two questions. Let $d_t=1$ if the task truly terminated at this step. Let $c_t=1$ if the next entry of the array belongs to the same episode. The first flag decides whether the next state has a future. The second decides whether we may continue the sum of errors into the next entry:

```math
\delta_t=r_{t+1}+\gamma(1-d_t)V(s_{t+1})-V(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda c_t\hat A_{t+1}.
```

At a true end, both the value and the sum stop. At a truncation the value of the last state is used, but the sum stops, because the next entry comes from another episode. Here $V(s_{t+1})$ must be the value of the last state *before* the reset. If the environment resets itself automatically, the program must ask for this state explicitly. If the time limit is part of the task, treat it as a true end and put the remaining time into the state. See also [Farama’s explanation of termination and truncation](https://farama.org/Gymnasium-Terminated-Truncated-Step-API).

**Practice.** Take $\gamma=0.9$, $\lambda=0.8$, rewards $(1,10)$, current values $(2,0)$ and next values $(4,100)$. The first transition ends a rollout by truncation, and the second belongs to a new episode that truly terminates. The first TD error is $1+0.9\cdot4-2=2.6$. The second is $10+0-0=10$; the value 100 is ignored, because the task is over. The advantages are $(2.6,10)$. A program that forgets the first boundary would add $0.72\cdot10$ to the first number.

The critic itself is trained towards $\hat A_t+V(s_t)$, which is the $\lambda$-return.

### On-policy and off-policy prediction

Up to here the data came from the policy we judge. Often they do not. A company has recorded a cautious robot and wants to know how a bold one would do. The policy that we judge is the **target policy** $\pi$. The one that produced the data is the **behaviour policy** $\mu$.

Suppose a random robot chooses each action with probability $1/2$, and we want the value of the bold one. Among the recorded episodes, those that happen to consist of deliveries only are typical for the bold robot. They are just too rare: two deliveries in a row have the probability 1 under $\pi$ and $1/4$ under $\mu$. So we multiply such an episode by 4 and all others by 0. This is **importance sampling**. For the general formula, compare the probability of a whole episode under both policies. The transition probabilities of the world are the same, so they cancel:

```math
\frac{P(\text{episode}\mid\pi)}{P(\text{episode}\mid\mu)}=\prod_t\frac{\pi(a_t\mid s_t)}{\mu(a_t\mid s_t)}=\prod_t\rho_t.
```

This is why we need no model. Weighting each return with the product of its ratios $\rho_t$ gives an unbiased estimate, provided that $\mu$ gives a positive probability to everything that $\pi$ may do.

The product is also the problem. For the robot with $T$ steps, the weight is $2^T$ with probability $2^{-T}$ and otherwise 0. Its mean is 1, but its mean square is $4^T\cdot2^{-T}=2^T$. So the variance grows exponentially with the length. Four improvements are common.

**Weighted importance sampling** divides by the sum of the weights instead of the number of episodes. The estimate is then an average of observed returns and cannot leave their range. It has a small bias that disappears with more data. **Per-decision** weights use a simple observation: a reward cannot depend on later actions. So the reward at step $t$ needs only the ratios up to $t$, and the later factors, which have the mean 1 and only add noise, are left out. **Doubly robust** estimates start from the prediction of a critic $\hat Q$ and use the weights only for the critic's *errors*. Let $w_t=\rho_0\cdots\rho_t$ with $w_{-1}=1$, and $\hat V(s)=\sum_a\pi(a\mid s)\hat Q(s,a)$. The estimate is

```math
\sum_t\gamma^t\Big[w_{t-1}\hat V(s_t)+w_t\big(r_{t+1}-\hat Q(s_t,a_t)\big)\Big].
```

For any critic the added terms cancel on average, since $\mathbb E[\rho_t\hat Q(s_t,a_t)\mid s_t]=\hat V(s_t)$. So the estimate stays unbiased even if the critic is wrong, as long as the behaviour probabilities are right. A good critic makes the noise small (Jiang and Li, 2016). The fourth improvement is to look only a few steps ahead and to bootstrap.

```python
# The value of the bold plan, estimated from robots that act at random.
import numpy as np

def logged(rng, n, horizon=30):
    """Episodes of a random robot: states, actions, rewards, alive flags."""
    s = np.zeros(n, int)
    S, A, Rw, On = [], [], [], []
    for t in range(horizon):
        a, luck = rng.integers(2, size=n), rng.random(n) < 0.5
        on = s != END
        moved = np.where(luck, s, np.minimum(s + 1, END))
        s2 = np.where(on, np.where(a == DELIVER, moved, F), END)
        gain = np.where((s == L) & ~luck, -1.0, 7.0)
        S.append(s); A.append(a); On.append(on)
        Rw.append(np.where(on & (a == DELIVER), gain, 0.0))
        s = s2
    return map(np.array, (S, A, Rw, On))

exact = evaluate([DELIVER, DELIVER, 0])
Q, V = q_values(exact), exact
rng = np.random.default_rng(0)
results = {k: [] for k in ("ordinary", "weighted", "per decision", "doubly robust")}
for trial in range(400):
    S, A, Rw, On = logged(rng, 500)
    ratio = np.where(On, 2.0 * (A == DELIVER), 1.0)     # pi = 1 or 0, mu = 1/2
    w = np.cumprod(ratio, axis=0)
    disc = GAMMA ** np.arange(len(S))[:, None]
    G = (disc * Rw).sum(0)
    results["ordinary"].append((w[-1] * G).mean())
    results["weighted"].append((w[-1] * G).sum() / max(w[-1].sum(), 1e-12))
    results["per decision"].append((disc * w * Rw).sum(0).mean())
    before = np.vstack([np.ones(S.shape[1]), w[:-1]])
    q_guess, v_guess = 0.8 * Q[S, A], 0.8 * V[S]        # a critic 20 percent low
    correction = disc * (w * (Rw - q_guess) + before * v_guess)
    results["doubly robust"].append(correction.sum(0).mean())
print("exact value at full battery: %.2f" % exact[F])
for name, x in results.items():
    print("%-13s mean %6.2f  standard deviation %5.2f"
          % (name, np.mean(x), np.std(x)))
```

| estimate of $V_F=15$ from 500 episodes | mean | standard deviation |
|---|---:|---:|
| ordinary importance sampling | 15.82 | 16.56 |
| weighted | 14.36 | 2.44 |
| per decision | 15.01 | 1.50 |
| doubly robust, critic 20 percent too low | 14.98 | 0.93 |

All use the same 500 episodes. The mean over 400 repetitions agrees with 15 within the sampling error, except for the weighted form, whose bias is visible. The ordinary estimate is useless although it is unbiased: in a single data set its typical error is larger than the value. Notice also what the last line does *not* say. The critic was 20 percent wrong, and the estimate still has the right mean.

**Bootstrapping with ratios.** One-step TD needs only one ratio: $V(s_t)\leftarrow V(s_t)+\alpha\rho_t\delta_t$. For longer returns, two ways of cutting the ratios are used, and they are easy to confuse. In a trace, each step multiplies the later TD errors by a coefficient. *Retrace* (Munos et al., 2016) uses $\lambda\min(1,\rho)$ there. This limits the variance and does not change the solution. The reason is that at the true values, each TD error with its own correct ratio has the mean zero, and zero remains zero however it is weighted. *V-trace* (Espeholt et al., 2018) has a second cut, at a limit $\bar\rho$, on the ratio of the TD error itself. This one does change the solution. The method then converges to the value of a policy between $\mu$ and $\pi$, proportional to $\min(\bar\rho\thinspace\mu(a\mid s),\pi(a\mid s))$. With $\bar\rho$ large enough, this is $\pi$ again.

Q-learning needs no ratio at all for one step. It asks for the value of taking $a_t$, whoever chose it, and continues in the target with the action that its own greedy policy would take. This is why it can learn from a large memory of old experience (Chapter 28).

## Mechanisms in depth: lemmas used everywhere else in RL

The Bellman equations are the vocabulary of reinforcement learning. A few further results do most of the work in proofs and in interviews. They are an exact formula for the difference between two policies, a bound on how errors of a model become errors of the values, the point to which TD with features converges, and the reason why it may not converge at all. We derive each of them and try it on a small example.

### A worked two-state evaluation

First a warm-up with matrices, because interviewers like to ask for one evaluation from beginning to end. A fixed policy has the transition matrix $`P_\pi=\begin{pmatrix}0.9&0.1\cr 0.2&0.8\end{pmatrix}`$, the rewards $r_\pi=(1,0)$ and $\gamma=0.9$. We solve $(I-\gamma P_\pi)v=r_\pi$. The matrix is

```math
I-\gamma P_\pi=\begin{pmatrix}1-0.81&-0.09\\-0.18&1-0.72\end{pmatrix}=\begin{pmatrix}0.19&-0.09\\-0.18&0.28\end{pmatrix}.
```

Its determinant is $0.19\cdot0.28-0.09\cdot0.18=0.0532-0.0162=0.0370$. The inverse of a $2\times2$ matrix exchanges the diagonal entries, changes the sign of the others and divides by the determinant. Multiplied by $(1,0)$, only its first column counts:

```math
v_\pi=\frac{1}{0.037}\begin{pmatrix}0.28\\0.18\end{pmatrix}\approx\begin{pmatrix}7.57\\4.86\end{pmatrix}.
```

Say two checks aloud. Both values lie between 0 and $R_{\max}/(1-\gamma)=10$. And state 2 earns nothing itself, but reaches state 1 often enough to be worth 4.86. If we iterated from zero instead, the error would shrink by at least the factor 0.9 per sweep. To go from 7.6 to $10^{-3}$ we need at most $\ln(7{,}600)/\ln(1/0.9)$ sweeps, which is 84.8, so 85. The true number is often smaller, because the factor $\gamma$ is the worst case.

### The performance-difference lemma

How much better is one policy than another? We have already seen the answer for the robot, $25-15=10$ from a full battery. The lemma explains where these 10 euros come from.

We need one more definition. If we start in $s_0$ and follow a policy, the state $s$ is visited at time $t$ with some probability. Weight time $t$ with $(1-\gamma)\gamma^t$; these weights sum to one. The result is the **discounted state distribution** or *occupancy*:

```math
d^\pi(s)=(1-\gamma)\sum_t\gamma^t\thinspace P(s_t=s\mid s_0,\pi).
```

It says which share of its discounted time the policy spends in $s$.

**Lemma.** For any two policies $\pi$ (old) and $\pi'$ (new),

```math
V^{\pi'}(s_0)-V^\pi(s_0)=\frac{1}{1-\gamma}\thinspace\mathbb E_{s\sim d^{\pi'}}\thinspace\mathbb E_{a\sim\pi'(\cdot\mid s)}\big[A^\pi(s,a)\big].
```

*Proof.* Follow the new policy and keep the *old* value function as a measuring stick. Along any path, the sum $\sum_t\gamma^t\big(\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)$ cancels term by term, and only $-V^\pi(s_0)$ is left, because the values are bounded and $\gamma^t$ goes to zero. So we may add it to the return of the new policy in place of $-V^\pi(s_0)$:

```math
V^{\pi'}(s_0)-V^\pi(s_0)=\mathbb E_{\pi'}\Big[\sum_t\gamma^t\big(r_{t+1}+\gamma V^\pi(s_{t+1})-V^\pi(s_t)\big)\Big].
```

Now take the mean of one bracket for a fixed state and action. The mean of $r_{t+1}+\gamma V^\pi(s_{t+1})$ is $Q^\pi(s_t,a_t)$. So the bracket has the mean $Q^\pi-V^\pi=A^\pi(s_t,a_t)$. Collecting the weights $\gamma^t$ of all visits to the same state gives $d^{\pi'}(s)/(1-\gamma)$. $\square$

*By hand.* The old policy is bold, the new one careful. At full battery both deliver, so the advantage there is 0. At low battery the careful robot charges, with the advantage $12-5=7$. How often is it there, counted with discount? From a full battery, the expected discounted visits satisfy $n_F=1+0.4n_F+0.8n_L$ and $n_L=0.4n_F$. So $n_F=1/0.28=3.571$ and $n_L=1.429$. The gain is $1.429\cdot7=10$. Exactly.

The lemma has a small print that explains much of modern reinforcement learning. The advantages belong to the *old* policy, but the states are weighted as the *new* policy will visit them. We have data only from the old one. If the new policy goes to states that the old one never saw, we cannot know the advantages there. Conservative policy iteration, TRPO and PPO (Chapter 29) use the old visits instead of the new ones, and keep the new policy close to the old, so that both visit almost the same states. The policy improvement theorem is a special case: the greedy policy has no negative advantage in *any* state, so the sum cannot be negative, wherever the policy goes.

### The simulation lemma: how model error becomes value error

Suppose we plan with a learned model whose transition probabilities $\hat P$ are slightly wrong. How wrong are the values? Assume for simplicity that the rewards are right. Measure the error of the model by the sum of absolute differences of one row, and suppose $\Vert\hat P(\cdot\mid s,a)-P(\cdot\mid s,a)\Vert_1\le\epsilon$ everywhere.

Write both Bellman equations, $v=r+\gamma P_\pi v$ and $\hat v=r+\gamma\hat P_\pi\hat v$, and subtract. Add and subtract $\gamma\hat P_\pi v$, so that each difference contains only one change:

```math
v-\hat v=\gamma(P_\pi-\hat P_\pi)v+\gamma\hat P_\pi(v-\hat v)
\quad\Longrightarrow\quad
v-\hat v=\gamma(I-\gamma\hat P_\pi)^{-1}(P_\pi-\hat P_\pi)v.
```

Now bound the three factors. An entry of $(P_\pi-\hat P_\pi)v$ is at most $\epsilon\Vert v\Vert_\infty$. The values are at most $R_{\max}/(1-\gamma)$. The inverse is a sum of discounted averages, so it enlarges the largest entry by at most $1/(1-\gamma)$. Together:

```math
\Vert v-\hat v\Vert_\infty\le\frac{\gamma\epsilon R_{\max}}{(1-\gamma)^2}.
```

The two factors $1/(1-\gamma)$ have different meanings. One is the size of the values that the wrong probabilities are multiplied with. The other counts for how many steps the mistakes go on.

*By hand.* Suppose our model of the careful robot says that the battery stays full with probability 0.6 instead of 0.5. Then $\epsilon=0.2$, and the bound is $0.8\cdot0.2\cdot7/0.04=28$. The true error is only 1.5: the wrong model gives $V_F=7/0.264=26.5$ instead of 25. No value in this problem can exceed $7/0.2=35$, so a bound of 28 says almost nothing. It is right, but loose.

**A sharper bound by comparing two walks.** Let the reward be between 0 and $R_{\max}$. Let two robots start together, one in the real world and one in the model, and give them the same luck as far as possible. If two distributions differ by $\epsilon$ in the sum of absolute differences, both robots can be made to move equally with probability at least $1-\epsilon/2$. (The part that both distributions share has this mass.) So after $t$ steps they are still together with probability at least $(1-\epsilon/2)^t$, and as long as they are together they earn the same. Write $\tau=\epsilon/2$. The difference of the returns is at most

```math
\sum_t\gamma^tR_{\max}\big(1-(1-\tau)^t\big)=R_{\max}\Big[\frac1{1-\gamma}-\frac1{1-\gamma(1-\tau)}\Big]=\frac{\gamma\tau R_{\max}}{(1-\gamma)(1-\gamma(1-\tau))}.
```

For small $\tau$ this is half of the first bound. For large $\tau$ it never exceeds $R_{\max}/(1-\gamma)$, as common sense demands. For the robot it gives 10 in place of 28. Lobel and Parr (2024) study how tight such bounds can be made and also obtain one that grows more slowly than the error of the model.

What does this mean for long plans? Let $\gamma=0.99$, so all values lie between 0 and $100R_{\max}$. Let the model be wrong in 1 percent of the cases per step, $\tau=0.01$. The formula allows an error of $0.0099/(0.01\cdot0.0199)\approx50$ times $R_{\max}$, half of the whole range. This is why model-based methods imagine only short pieces of the future or use several models (Chapter 30). There is a second danger. A planner *searches* for high values, so it will find the places where the model is too optimistic.

```python
# Performance difference, simulation lemma and occupancies on the battery robot.
import numpy as np
from scipy.optimize import linprog
s = np.arange(3)
bold, careful = [DELIVER, DELIVER, 0], [DELIVER, CHARGE, 0]
v_bold, v_careful = evaluate(bold), evaluate(careful)
start = np.array([1.0, 0, 0])

# Expected discounted number of visits of the careful robot, started at full.
visits = np.linalg.solve(np.eye(3) - GAMMA * P[s, careful].T, start)
advantage = q_values(v_bold)[s, careful] - v_bold
print("visits", np.round(visits, 3), "advantage", np.round(advantage, 3),
      "gain", visits @ advantage, "=", v_careful[F] - v_bold[F])

# A wrong model: the battery stays full with probability 0.6 instead of 0.5.
P_model = P.copy()
P_model[F, DELIVER, [F, L]] = [0.6, 0.4]
v_model = np.linalg.solve(np.eye(3) - GAMMA * P_model[s, careful], R[s, careful])
tv, rmax, g = 0.1, 7.0, GAMMA            # tv: half of the L1 distance 0.2
print("value error %.3f, classical bound %.1f, coupling bound %.2f"
      % (abs(v_model - v_careful).max(), g * 2 * tv * rmax / (1 - g) ** 2,
         rmax * g * tv / ((1 - g) * (1 - g * (1 - tv)))))

# The dual program: choose visits x(F,D), x(F,C), x(L,D), x(L,C).
reward = np.array([7.0, 0.0, 3.0, 0.0])
flow = np.array([[1 - 0.8 * 0.5, 1 - 0.8, 0.0, -0.8],
                 [-0.8 * 0.5, 0.0, 1 - 0.8 * 0.5, 1.0]])
for limit in (None, 1.0):
    extra = {} if limit is None else dict(A_ub=[[0, 0, 0, 1.0]], b_ub=[limit])
    sol = linprog(-reward, A_eq=flow, b_eq=[1.0, 0.0], method="highs", **extra)
    x = sol.x
    print("limit on charging %s: value %.2f, visits %s, P(charge | low) = %.2f"
          % (limit, -sol.fun, np.round(x, 3), x[3] / (x[2] + x[3])))
```

The program checks the performance difference, compares the two bounds, and solves the linear programs of the section "Planning as a linear program".

### Linear TD converges to a projected fixed point

Suppose each state is described by a few numbers, the **features** $\phi(s)\in\mathbb R^k$, and the prediction is $V_\theta(s)=\phi(s)^\top\theta$. Put the feature vectors into the rows of a matrix $\Phi$. Then the table of all predictions is $\Phi\theta$. With fewer features than states, most value functions cannot be represented. Where does TD go then?

Let state $s$ appear in the data with the frequency $d(s)$, and let $D$ be the diagonal matrix of these frequencies. We take the mean of one TD update over the data. A single update changes $\theta$ by $\alpha\thinspace\phi(s)\big(r+\gamma\phi(s')^\top\theta-\phi(s)^\top\theta\big)$. Its mean over $s\sim d$ and the next state is $\alpha(b-A\theta)$ with

```math
A=\Phi^\top D(I-\gamma P_\pi)\Phi,\qquad b=\Phi^\top Dr_\pi.
```

On average TD stands still when $A\theta=b$, so at $\theta_{\mathrm{TD}}=A^{-1}b$.

*By hand.* Take the careful robot and a single feature, $\phi(F)=2$ and $\phi(L)=1$. So we insist that a full battery is worth exactly twice a low one, which is wrong (25 and 20). The careful robot is in the state "full" two thirds of the time. (It leaves "full" with probability $1/2$ and always comes back after one day, so the full days are twice as many.) At full battery, the mean next feature is 1.5, so the contribution to $A$ is $\frac23\cdot2\cdot(2-0.8\cdot1.5)=1.0667$. At low battery it is $\frac13\cdot1\cdot(1-0.8\cdot2)=-0.2$. So $A=0.8667$. For $b$ we get $\frac23\cdot2\cdot7=9.333$. Hence $\theta_{\mathrm{TD}}=10.77$, and the predictions are 21.5 and 10.8. The best fit to the true values, with the same weights, is another number: $\theta=\frac{\frac23\cdot2\cdot25+\frac13\cdot20}{\frac23\cdot4+\frac13}=\frac{40}{3}=13.33$, with the predictions 26.7 and 13.3. So TD does not find the best fit, even with infinitely many data. Regression on Monte Carlo returns would.

**What the TD solution means.** Apply the Bellman operator to a prediction $\Phi\theta$. The result can usually not be represented by the features. Now *project* it back, that is, take the representable table that is closest to it, where the squared differences are weighted with $d$. Call this projection $\Pi_D$. The TD solution is the prediction that this pair of steps leaves unchanged:

```math
\Phi\theta=\Pi_D\thinspace T^\pi\Phi\theta.
```

To verify it, recall that the weighted least-squares projection leaves a remainder that is orthogonal to all features. So the equation says $\Phi^\top D(T^\pi\Phi\theta-\Phi\theta)=0$, which is $b-A\theta=0$.

**Why it exists on-policy.** Measure the size of a table by $\Vert x\Vert_D^2=\sum_sd(s)x(s)^2$. On-policy, $d$ is the **stationary distribution** of the policy: if the state today has the distribution $d$, so has the state tomorrow, $\sum_sd(s)P_\pi(s,s')=d(s')$. Then averaging with $P_\pi$ makes no table larger:

```math
\Vert P_\pi x\Vert_D^2=\sum_sd(s)\Big(\sum_{s'}P_\pi(s,s')x(s')\Big)^2\le\sum_sd(s)\sum_{s'}P_\pi(s,s')x(s')^2=\sum_{s'}d(s')x(s')^2.
```

The inequality is Jensen's: the square of a mean is at most the mean of the squares. The last equality is stationarity. This is the point that fails off-policy. A projection does not lengthen a vector either. So $\Pi_DT^\pi$ is a contraction with the factor $\gamma$ in this norm, and it has exactly one fixed point.

The same inequality shows that TD moves towards it. For a vector $\theta$ with $x=\Phi\theta$, we have $\theta^\top A\theta=x^\top Dx-\gamma x^\top DP_\pi x$. By Cauchy–Schwarz the second part is at most $\gamma\Vert x\Vert_D\Vert P_\pi x\Vert_D\le\gamma\Vert x\Vert_D^2$. So

```math
\theta^\top A\thinspace\theta\ge(1-\gamma)\Vert\Phi\theta\Vert_D^2>0
```

for every $\theta\ne0$, if no feature is a combination of the others. A matrix with this property pulls every error towards zero.

**How good is the solution?** The error $v_\pi-\Phi\theta_{\mathrm{TD}}$ has two parts. One is $v_\pi-\Pi_Dv_\pi$, which no choice of $\theta$ can avoid. The other, $\Pi_Dv_\pi-\Phi\theta_{\mathrm{TD}}$, lies in the space of the features. Both are orthogonal, so Pythagoras applies. For the second part use that $v_\pi$ and $\Phi\theta_{\mathrm{TD}}$ are fixed points of $T^\pi$ and $\Pi_DT^\pi$. It equals $\Pi_DT^\pi v_\pi-\Pi_DT^\pi\Phi\theta_{\mathrm{TD}}$, so its norm is at most $\gamma\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D$. Hence

```math
\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D^2
\le\Vert v_\pi-\Pi_Dv_\pi\Vert_D^2+\gamma^2\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D^2 .
```

Bring the last term to the left and take the root:

```math
\Vert v_\pi-\Phi\theta_{\mathrm{TD}}\Vert_D\le\frac1{\sqrt{1-\gamma^2}}\Vert v_\pi-\Pi_Dv_\pi\Vert_D.
```

For $\gamma=0.8$ the factor is 1.67. For the robot with one feature, the weighted errors are 6.03 for TD and 4.08 for the best fit, a ratio of 1.48. For $\gamma=0.99$ the factor is about 7. This constant comes from Tsitsiklis and Van Roy (1997); one also finds the weaker $1/(1-\gamma)$. TD pays with this extra error for its smaller noise.

### A two-state off-policy divergence

Now we break one assumption, and everything falls apart. Take two states with one feature each, $\phi_1=1$ and $\phi_2=2$. So the predictions are $\theta$ and $2\theta$. State 1 leads to state 2, state 2 leads to itself, and all rewards are zero. The true values are zero, and $\theta=0$ represents them perfectly.

Suppose the data contain only the step from state 1 to state 2. This happens when another policy produced the data, or when a memory delivers such steps too often. The TD update is

```math
\theta\leftarrow\theta+\alpha\big(0+\gamma\cdot2\theta-\theta\big)\cdot1=\big(1+\alpha(2\gamma-1)\big)\theta.
```

For $\gamma>1/2$ the factor is larger than 1. Start with $\theta=1$, $\gamma=0.9$ and $\alpha=0.1$. After one step we have 1.08, after 100 steps about $2{,}200$. The mechanism is easy to see. State 1 wants to reach the target $2\gamma\theta$, which is larger than its own value $\theta$. So $\theta$ grows. But this raises the target, too, and by more. On-policy, state 2 would be visited as well. Its own update pulls $\theta$ down, because there the target $\gamma\cdot2\theta$ is smaller than $2\theta$. This correction is missing in our data.

In the language of the last section, $A=\phi_1(\phi_1-\gamma\phi_2)=1-2\gamma$, which is negative. With all weight on state 2, where the on-policy process ends up, $A=2(2-2\gamma)>0$.

Three ingredients are involved: function approximation (both states share $\theta$), bootstrapping (the target contains $\theta$), and off-policy data (state 2 is not updated). Each two of them are harmless in this example. With a table, the values do not influence each other. With Monte Carlo targets, the target is the fixed number 0. With on-policy data, state 2 corrects. All three together can diverge. Sutton and Barto call this the **deadly triad**. Chapter 28 follows it into deep Q-learning. The remedies, gradient TD, regularized target networks and others, are derived below.

### Batch TD and batch Monte Carlo disagree on the same data

Here is the promised small example (Sutton and Barto). We have eight recorded episodes without discount. One goes from A to B with reward 0 and ends after B with reward 0. Six consist only of B with reward 1. One consists only of B with reward 0. What are $V(A)$ and $V(B)$?

For B everybody agrees: six of eight visits gave 1, so $V(B)=0.75$. For A, Monte Carlo looks at the only return ever seen from A. It was 0, so $V(A)=0$. This fits the recorded data perfectly. TD thinks differently. A always led to B, with reward 0. So A is worth what B is worth, $V(A)=0.75$. This is the value in the estimated Markov model.

Which answer is better? If the state is a complete description, TD's answer will predict future episodes from A better, because it uses all eight episodes to judge B. If coming from A changes what happens in B, Monte Carlo is right on average and TD is wrong forever, as in the cue world above. So this is not a question of numerical tricks. Bootstrapping is an *assumption about the state*. Interviewers use the example to see whether a candidate knows that.

### Planning as a linear program

The optimal values can also be found by a standard tool of optimization, the *linear program*: minimize a linear function under linear inequalities. This view is less common in learning, but it is the easiest way to add constraints.

Call a table $v$ *sufficient* if $v(s)\ge R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v(s')$ for all states and actions, that is, $v\ge T^\ast v$. The optimal values satisfy this with equality for the best action. And every sufficient table lies above them: $v\ge T^\ast v\ge(T^\ast)^2v\ge\cdots\to V^\ast$, because $T^\ast$ keeps the order. So $V^\ast$ is the smallest sufficient table, and we find it by

```math
\min_v\sum_s\mu_0(s)v(s)\quad\text{subject to}\quad v\ge R_a+\gamma P_av\ \text{for all }a,
```

where $\mu_0$ is any start distribution that gives every state a positive weight, and $R_a$ and $P_a$ are the rewards and transitions of action $a$.

Every linear program has a partner, its **dual**. Here the dual variables have a clear meaning. Let $x(s,a)\ge0$ be the expected discounted number of times that we take action $a$ in state $s$. These numbers cannot be chosen freely. Whoever is in $s'$ either started there or came from somewhere, one step earlier:

```math
\sum_ax(s',a)=\mu_0(s')+\gamma\sum_{s,a}P(s'\mid s,a)\thinspace x(s,a).
```

This is a balance of flow. The total discounted reward is $\sum_{s,a}x(s,a)R(s,a)$, and the dual maximizes it. From a solution we read off the policy, $\pi(a\mid s)=x(s,a)/\sum_{a'}x(s,a')$. Every flow belongs to such a policy and vice versa. So choosing a policy and choosing a flow are the same thing, but in terms of the flow everything is *linear*.

*By hand.* Start with a full battery. The careful robot has $x(F,\text{deliver})=3.571$ and $x(L,\text{charge})=1.429$, and its reward is $7\cdot3.571=25$.

Now add a constraint. The charging station is shared, and our robot may use it at most once in the discounted count: $x(L,\text{charge})\le1$. Let it charge exactly once. The balance at full battery is $x_F=1+0.4x_F+0.8$, so $x_F=3$. The balance at low battery is $1+x_L=0.4\cdot3+0.4x_L$, where $x_L$ counts the risky deliveries, so $x_L=\frac13$. The reward is $7\cdot3+3\cdot\frac13=22$. The policy at low battery is to charge with probability $1/(1+\frac13)=0.75$ and to gamble otherwise. The program above, which uses a general solver, finds the same numbers.

So with a constraint the best policy can be **random**. Without constraints a deterministic one is always enough. Geometrically, the solution of a linear program lies at a corner of the allowed region. The corners of the original region are the deterministic policies. A constraint cuts through the region and creates new corners, which are mixtures. This is the basis of *constrained MDPs*, which are used for safety limits.

### A worked debugging question

A critic for a robot task predicts values near −30 in all states. The discounted returns in the log are near −5. The reward is about −0.3 per step, and $\gamma=0.99$. What do you check?

Begin with the size of the numbers. A reward of −0.3 forever is worth $-0.3/(1-0.99)=-30$. So the critic believes that the task never ends. This can be a mistake or not. If the episodes truly end, for example because the robot reaches its goal, then the program forgets to set the value of the end to zero. If the episodes are cut by a time limit, the critic may be *right* and the comparison wrong. The logged return stops at the cut, the true return does not. How long would an episode have to be? $-30(1-0.99^T)=-5$ gives $T\approx18$. So ask first how long the episodes are and why they stop, and add $\gamma^T$ times the value of the last state to the logged returns before comparing.

Next, check the index of the reward. If it is shifted by one place, each state is blamed for the reward of another. Then test the critic against the corrected returns of fresh episodes of the current policy, and look at where the error lies. If it is large mainly in states that the policy rarely visits, there are too few data, and the target is not to blame. If the critic is trained from a memory of older policies, sort the errors by the age of the data. An error that grows with the age points to off-policy data and not to a programming error.

### Executable MDP checks

The following program tests the statements of this section on a random MDP: the two-state evaluation, the performance-difference lemma, the bound of the simulation lemma, the bound for linear TD, and the divergence.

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

In this random example the error of TD is 1.66 times the error of the best fit, below the bound of 2.29 for $\gamma=0.9$. The value of $\theta$ in the two-state example has grown to about $2{,}200$. Such a program tests each statement on one example. The proofs are what establishes them in general.

## Theory in depth: optimality, complexity and stochastic approximation

This part proves the results that an expert may be asked to show on a whiteboard: that an optimal deterministic policy exists, what we lose by acting on inaccurate values, why policy iteration is so fast, and when TD converges. Where a full proof is long, we give the statement, its assumptions and the main idea, and say so. A program after each block tests the claims on a small example. These programs have names that begin with `t27_` and their own random generators.

### Deterministic optimal policies exist, and greedy policies lose at most $2\gamma\varepsilon/(1-\gamma)$

We need two simple facts about the operators. First, both keep the order: if $u\le v$ in every state, then $T^\pi u\le T^\pi v$ and $T^\ast u\le T^\ast v$. They add fixed rewards to averages with nonnegative weights, and a maximum keeps the order as well. This property is called **monotonicity**. Second, $T^\pi v\le T^\ast v$ for every policy, because the largest action value is at least any average of the action values.

**Theorem (existence).** Let $v^\ast$ be the unique fixed point of $T^\ast$. Let $\pi^\ast$ be a deterministic policy that chooses in each state an action with the largest value of $R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)v^\ast(s')$. Then $v_{\pi^\ast}=v^\ast$, and $v^\ast\ge v_\pi$ for every policy $\pi$ that depends only on the state.

*Proof.* The greedy choice means that $T^{\pi^\ast}v^\ast=T^\ast v^\ast$, and this is $v^\ast$. So $v^\ast$ is a fixed point of $T^{\pi^\ast}$. But the only fixed point of this operator is the value of the policy. Hence $v_{\pi^\ast}=v^\ast$. Now take any other policy $\pi$. By the second fact, $T^\pi v^\ast\le T^\ast v^\ast=v^\ast$. Apply $T^\pi$ again to both sides; by the first fact the order stays, so $(T^\pi)^2v^\ast\le T^\pi v^\ast\le v^\ast$. Going on like this, $(T^\pi)^kv^\ast\le v^\ast$ for every $k$. The left side tends to $v_\pi$. $\square$

Could a policy with a memory do better, for example one that gambles only after two quiet days? No. Consider any rule that may use the whole past. At time $t$ in the state $S_t$, the Bellman optimality equation says that for every action the mean of $R_{t+1}+\gamma v^\ast(S_{t+1})$ is at most $v^\ast(S_t)$. This remains true if the action is chosen at random or with the help of the past. Multiply by $\gamma^t$ and add the inequalities for $t=0,\ldots,T-1$. The values in between cancel, and we get

```math
\mathbb E\left[\sum_{t=0}^{T-1}\gamma^t R_{t+1}+\gamma^T v^\ast(S_T)\ \middle|\ S_0=s\right]\le v^\ast(s).
```

As $T$ grows, the last term vanishes, because $v^\ast$ is bounded. So no rule earns more than $v^\ast(s)$. We used that the state is visible, that there are no additional constraints, and that $\gamma<1$. If the state is hidden, memory helps. If there is a constraint, randomness helps, as we saw with the charging station.

**Theorem (greedy-policy loss).** If $\Vert v-v^\ast\Vert_\infty\le\varepsilon$ and $\pi$ is greedy with respect to $v$, then $\Vert v^\ast-v_\pi\Vert_\infty\le2\gamma\varepsilon/(1-\gamma)$.

*Proof.* Greedy means $T^\pi v=T^\ast v$. We insert this number between the two values that we want to compare:

```math
v^\ast-v_\pi=(T^\ast v^\ast-T^\ast v)+(T^\pi v-T^\pi v_\pi).
```

By the contraction, the first bracket is at most $\gamma\varepsilon$. The second is at most $\gamma\Vert v-v_\pi\Vert_\infty$. The way from $v$ to $v_\pi$ leads over $v^\ast$, so this is at most $\gamma(\varepsilon+\Vert v^\ast-v_\pi\Vert_\infty)$. Call the loss $L=\Vert v^\ast-v_\pi\Vert_\infty$. Then $L\le\gamma\varepsilon+\gamma\varepsilon+\gamma L$, so $L(1-\gamma)\le2\gamma\varepsilon$. $\square$

**The bound can be reached.** Let state 0 have two actions. "Stay" brings nothing and remains in state 0. "Go" brings nothing and leads to state 1, which pays $b$ at every step forever. The true values are $b/(1-\gamma)$ in state 1 and $\gamma b/(1-\gamma)$ in state 0. Now let the estimate be too high by $\varepsilon$ in state 0 and too low by $\varepsilon$ in state 1. Staying looks better if $\gamma v(0)>\gamma v(1)$. The true difference of the two values is $b$, and the errors change it by $2\varepsilon$. So if $b$ is a little smaller than $2\varepsilon$, the agent stays forever, earns nothing, and loses $\gamma b/(1-\gamma)\approx2\gamma\varepsilon/(1-\gamma)$. The 2 comes from two errors with opposite signs. The factor $1/(1-\gamma)$ appears because the same small mistake is repeated at every step.

Note what the theorem does not promise. An error of $\varepsilon$ in *every* state is a strong assumption. A network is trained to have a small error on average, over the data. In rare states the error may be large, and one bad state can be enough. Chapter 28 returns to this.

### Policy iteration is Newton's method

Policy iteration needs surprisingly few rounds. For the robot it was one, and for problems with hundreds of states it is often fewer than ten. There is a good explanation: it is Newton's method.

Newton's method finds a zero of a function $F$. At the present point it replaces $F$ by its tangent and goes to the zero of the tangent: $v_{k+1}=v_k-J^{-1}F(v_k)$, where $J$ is the matrix of derivatives. The optimality equation is such a problem, with $F(v)=T^\ast v-v$. The function $T^\ast$ contains a maximum over actions. As long as the best actions do not change, the maximum is simply the row of the best action, and $F$ is linear: $F(v)=r_\pi+\gamma P_\pi v-v$, where $\pi$ is the greedy policy for $v$. Its derivative there is $\gamma P_\pi-I$. So $F$ consists of flat pieces, one for each greedy policy.

Let $\pi=\pi_{k+1}$ be greedy for $v_k$. The Newton step is

```math
\begin{aligned}
v_{k+1}&=v_k-(\gamma P_\pi-I)^{-1}\big(r_\pi+(\gamma P_\pi-I)v_k\big)\\
&=v_k-(\gamma P_\pi-I)^{-1}r_\pi-v_k=(I-\gamma P_\pi)^{-1}r_\pi=v_\pi .
\end{aligned}
```

So the Newton step lands exactly on the value of the greedy policy. This is policy iteration (Puterman and Brumelle, 1979).

Newton's method is known to be very fast near the solution. Here there are finitely many pieces, so it is even exact once the right piece is reached. Value iteration, in comparison, multiplies the error by about $\gamma$ in each round, whether it is near or far. The price per round differs. Policy iteration solves a linear system, on the order of $\vert\mathcal S\vert^3$ operations if done directly. A round of value iteration costs on the order of $\vert\mathcal S\vert^2\vert\mathcal A\vert$.

**Complexity.** Is the number of rounds always small? This has been studied for decades, and the answer depends on $\gamma$. Write $m$ for the number of state-action pairs. For a *fixed* discount, Ye (2011) showed that the number of rounds is bounded by a polynomial in the number of states and actions, whatever the rewards are. Such a bound is called *strongly polynomial*. Hansen, Miltersen and Zwick (2013) improved it to the order of $\frac m{1-\gamma}\log\frac n{1-\gamma}$ with $n$ states, and Scherrer (2016) to $\frac m{1-\gamma}\log\frac1{1-\gamma}$. The factor $1/(1-\gamma)$ matters. If $\gamma$ may come closer to 1 as the problem grows, there are families of problems on which policy iteration needs exponentially many rounds (Fearnley, 2010, for total and average reward; Hollanders, Delvenne and Jungers, 2012, for discounted reward). A preprint by Zhong and Ye (2026) reports exponential lower bounds even for deterministic transitions and a constant number of actions per state. The number of rounds that *value* iteration needs to find an optimal policy can grow without limit, because two actions whose values are nearly equal are separated only when the error is smaller than their difference (Feinberg and Huang, 2014). We cite these results and do not prove them here.

The laboratory builds a random MDP with 300 states, 3 actions and $\gamma=0.99$, in which each state leads to few others. It starts from $v=0$. The errors of policy iteration are 1.3, then 0.038, then zero up to rounding. After the same three rounds, value iteration is still wrong by about 72. Each step is checked to equal the Newton step. The second part disturbs $v^\ast$ at random 60 times and measures the loss of the greedy policy. The largest loss is only 4 percent of the bound. In the two-state construction it is 100 percent.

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

Discounting is one of three common ways to add up rewards. Questions about the other two are frequent in interviews for robotics, operations and training of language models.

**Finite horizon.** Suppose there are exactly $H$ steps and no discount. Then the value depends on how many steps are left. Let $V_h(s)$ be the best expected reward from step $h$ on. After the last step nothing comes, so $V_H=0$, and we calculate backwards:

```math
V_h(s)=\max_a\Big[R(s,a)+\sum_{s'}P(s'\mid s,a)V_{h+1}(s')\Big].
```

This is called *backward induction*. After $H$ sweeps the answer is exact, and we need no contraction.

*By hand.* With one day left, the robot delivers in both states and gets 7 or 3. With two days left and a low battery, delivering is worth $3+\frac12\cdot3=4.5$ and charging is worth $0+7=7$. So with two days left it should charge, and on the last day it should gamble. The best policy **depends on the time**. Near the end nobody invests any more. The training of language models with a maximum length is of this kind. In practice one uses a single policy for all positions and trusts that the text so far tells it where it is.

**Average reward.** For a task without an end, a natural goal is the mean reward per step in the long run, the **gain**

```math
g_\pi=\lim_{T\to\infty}\frac1T\thinspace\mathbb E_\pi\Big[\sum_{t=0}^{T-1}r_{t+1}\Big].
```

We assume that the policy visits one group of states again and again, no matter where it starts. An MDP with this property for all policies is called *unichain*. Then the gain does not depend on the start. It is the mean reward under the stationary distribution, $g_\pi=d_\pi^\top r_\pi$. The careful robot has a full battery two thirds of the time, so its gain is $\frac23\cdot7=4.67$ euros per day.

The gain alone does not say which state is better to start in. That is told by the **bias** $h_\pi(s)$: the total expected amount by which the rewards from $s$ exceed the gain. It satisfies an equation that looks like Bellman's, with the gain subtracted. This is the *Poisson equation*:

```math
h_\pi=r_\pi-g_\pi\mathbf 1+P_\pi h_\pi,\qquad d_\pi^\top h_\pi=0 .
```

Here $\mathbf 1$ is the vector of ones. The second condition is needed, because adding a constant to $h_\pi$ would not disturb the first. *By hand:* for the careful robot, the row of the low battery reads $h_L=0-4.67+h_F$, so $h_F-h_L=4.67$. With $\frac23h_F+\frac13h_L=0$ we get $h_F=1.56$ and $h_L=-3.11$.

The best gain solves $g^\ast+h(s)=\max_a[R(s,a)+\sum_{s'}P(s'\mid s,a)h(s')]$. Without a discount the operator is no contraction in the largest entry, and plain value iteration grows without end, by about $g^\ast$ per sweep. *Relative value iteration* subtracts the value of one fixed state after each sweep. For unichain problems without periodic behaviour it converges, and the subtracted number tends to $g^\ast$. Learning works in the same way. *Differential TD* uses the error $\delta_t=r_{t+1}-\bar g+V(s_{t+1})-V(s_t)$ and changes both $V$ and the estimate $\bar g$ of the gain with it (Wan, Naik and Sutton, 2021). One warning is recent. Antrobius and Zhang (2026) construct a case in which differential TD converges if each state has its own step-size counter and diverges with one common counter.

**The bridge between both criteria.** For $\gamma$ near 1, discounted values have a simple form. Write $P_\pi^\ast$ for the limit of $P_\pi^t$ (for a unichain policy without period, each of its rows is $d_\pi^\top$), and split each power into this limit and the rest:

```math
v_\pi^\gamma=\sum_t\gamma^tP_\pi^tr_\pi=\sum_t\gamma^tP_\pi^\ast r_\pi+\sum_t\gamma^t(P_\pi^t-P_\pi^\ast)r_\pi .
```

In the first sum, $P_\pi^\ast r_\pi$ is the gain in every state, and $\sum_t\gamma^t=1/(1-\gamma)$. In the second sum, the differences shrink exponentially in $t$, so for $\gamma\to1$ it tends to $\sum_t(P_\pi^t-P_\pi^\ast)r_\pi$. This is the total excess over the gain, which is the bias. Hence

```math
v^\gamma_\pi=\frac{g_\pi}{1-\gamma}\mathbf 1+h_\pi+O(1-\gamma).
```

This is called the **Laurent expansion**. In matrix form the bias is $h_\pi=H_\pi r_\pi$ with $H_\pi=(I-P_\pi+P_\pi^\ast)^{-1}-P_\pi^\ast$, the *deviation matrix*. (To see this, note that $(P_\pi-P_\pi^\ast)^t=P_\pi^t-P_\pi^\ast$ for $t\ge1$, and sum the geometric series.) Periodic chains need averages in place of the limit; Puterman (1994, §8.2) gives the general statement. *By hand:* for the careful robot and $\gamma=0.8$, the formula gives $4.667/0.2+1.556=24.9$ and $23.33-3.11=20.2$. The exact values are 25 and 20, although 0.8 is not close to 1.

The expansion has a practical message. For $\gamma=0.999$ the value consists of a huge common number, a thousand times the gain, and a small part that differs between the states. A network has to learn both, but only the small part matters for decisions.

**Blackwell optimality.** Is there a policy that is right for every discount close to 1? Yes. Blackwell (1962) proved that there are a $\gamma_0<1$ and a deterministic policy that is optimal for all $\gamma$ between $\gamma_0$ and 1. *Idea of the proof.* Solving $(I-\gamma P_\pi)v=r_\pi$ with Cramer's rule shows that each value is a fraction of two polynomials in $\gamma$. The difference of two such functions is either zero everywhere or has finitely many zeros. There are finitely many deterministic policies and states. So beyond the last zero the order of the policies no longer changes. By the expansion, such a policy has the largest gain, and among those with the largest gain it has the largest bias.

For our robot the threshold is 0.388: above it, the careful policy is optimal. In general nobody tells us where the threshold lies. With a discount that is too small, we may optimize the wrong thing perfectly.

The laboratory uses a random problem with six states and three actions in which action 0 pays more at once. For 500 discounts between 0.5 and 0.999 it calculates the best policy. It changes once, at $\gamma\approx0.881$. Comparing all 729 deterministic policies confirms that the later one has the largest gain, 0.8996, and relative value iteration finds the same number. The last lines test the expansion. When $1-\gamma$ becomes ten times smaller, both errors become ten times smaller as well.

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

When does TD converge? The question belongs to an old theory. Robbins and Monro (1951) studied how to find the zero of a function that can be observed only with noise:

```math
\theta_{t+1}=\theta_t+\alpha_t\big(h(\theta_t)+M_{t+1}\big).
```

Here $h(\theta)$ is the mean direction, and $M_{t+1}$ is the noise, whose mean is zero whatever has happened before. For linear TD, the mean direction is $h(\theta)=b-A\theta$, and the noise is the difference between one sampled update and this mean.

**The ODE method.** For small steps the noise averages out, and $\theta_t$ follows the smooth curve $\dot\theta=h(\theta)$, an ordinary differential equation (ODE). If all solutions of this equation run into one point $\theta^\ast$, we expect the noisy sequence to go there, too. *Theorem (stated).* Suppose $h$ changes at most proportionally to $\theta$ (it is Lipschitz), the noise has a conditional variance of at most $K(1+\Vert\theta_t\Vert^2)$, the sequence stays bounded, and the steps satisfy $\sum\alpha_t=\infty$ and $\sum\alpha_t^2< \infty$. If the ODE has a globally asymptotically stable point $\theta^\ast$, then $\theta_t\to\theta^\ast$ with probability 1 (Ljung, 1977; Borkar and Meyn, 2000, who also give a condition under which the sequence stays bounded). The first condition on the steps lets the sequence travel any distance. The second keeps the total variance of the added noise, which is of the order $\sum\alpha_t^2$, finite.

For linear TD the ODE is $\dot\theta=b-A\theta$. The distance to the solution, $e=\theta-\theta_{\mathrm{TD}}$, follows $\dot e=-Ae$. It goes to zero from every start exactly if all eigenvalues of $A$ have a positive real part. On-policy we proved more, $\theta^\top A\theta>0$, and TD converges. If the samples come one after another from a single run, they are not independent, and the proof also needs that the chain forgets its past quickly enough (Tsitsiklis and Van Roy, 1997). Off-policy, $A$ may have an eigenvalue with a negative real part, for example $1-2\gamma$ in our two-state case. So convergence and divergence are statements about one matrix.

**Networks: the same matrix with a kernel.** For a wide network that changes little during training, the predictions follow the same kind of equation. Let the entry $K(s,s')=\nabla_\theta V(s)^\top\nabla_\theta V(s')$ say how strongly an update at $s'$ changes the prediction at $s$. The mean TD update adds $D(r_\pi+\gamma P_\pi v-v)$ at the visited states, and $K$ spreads it over the table of predictions $v$:

```math
\dot v=K D\big(r_\pi-(I-\gamma P_\pi)v\big)=-K D(I-\gamma P_\pi)(v-v_\pi).
```

For linear features $K=\Phi\Phi^\top$. So learning is stable if the eigenvalues of $KD(I-\gamma P_\pi)$ have positive real parts (for the parts that $K$ can reach). In the two-state example, an update in state 1 moves the prediction of state 1 by 1 unit and that of state 2 by 2 units, so the first column of $K$ is $(1,2)$. With updates in state 1 only, the eigenvalue that matters is $1-2\gamma$, the number we know already. Chapter 28 uses this matrix to explain when deep Q-learning diverges.

**How fast? A finite-time bound.** We now fix the step size $\alpha$ and take independent samples $s\sim d_\pi$, $s'\sim P_\pi(s,\cdot)$. Let $e_t=\theta_t-\theta_{\mathrm{TD}}$ and let $g_t$ be the sampled update, so $e_{t+1}=e_t+\alpha g_t$ and $\mathbb E[g_t\mid\theta_t]=-Ae_t$. Assume that $\mathbb E\Vert g_t\Vert^2\le G^2$ during the run. (Bhandari, Russo and Singal, 2018, guarantee this by projecting $\theta$ back into a ball.) Let $\omega$ be the smallest eigenvalue of $\Phi^\top D\Phi$. Then the inequality from the last part gives $e^\top Ae\ge(1-\gamma)\omega\Vert e\Vert^2$. Write $\lambda=(1-\gamma)\omega$; this is not the $\lambda$ of TD($\lambda$). Multiply out the square:

```math
\mathbb E\Vert e_{t+1}\Vert^2=\mathbb E\Vert e_t\Vert^2-2\alpha\thinspace\mathbb E[e_t^\top Ae_t]+\alpha^2\mathbb E\Vert g_t\Vert^2\le(1-2\alpha\lambda)\mathbb E\Vert e_t\Vert^2+\alpha^2G^2 .
```

Insert this inequality into itself again and again. The first part shrinks by $1-2\alpha\lambda$ each time. The added parts form a geometric series with the sum at most $\alpha^2G^2/(2\alpha\lambda)$:

```math
\mathbb E\Vert\theta_t-\theta_{\mathrm{TD}}\Vert^2\le(1-2\alpha\lambda)^t\Vert\theta_0-\theta_{\mathrm{TD}}\Vert^2+\frac{\alpha G^2}{2\lambda}.
```

The two terms pull in opposite directions. A large step forgets the start quickly, but it leaves a large permanent noise. A small step does the reverse. Both terms become worse when $\gamma$ comes close to 1, through $\lambda$. Falling steps, or a constant step whose results are averaged over time (*Polyak–Ruppert averaging*), remove the floor. Srikant and Ying (2019) give such bounds for samples from one long run.

### How many samples do evaluation and planning need?

Suppose we may ask a simulator for a next state of any state and action, as often as we like. This is called a **generative model**. We estimate $\hat P$ from $N$ answers per pair, plan in the estimated model, and use the resulting policy. How many answers are needed in total so that the policy is within $\varepsilon$ of the best one?

The answer, up to logarithms, is

```math
\frac{\vert\mathcal S\vert\vert\mathcal A\vert}{(1-\gamma)^3\varepsilon^2}.
```

No method can do better in the worst case; this is called the **minimax rate**. Azar, Munos and Kappen (2012) proved it for estimating $Q^\ast$, from both sides. Agarwal, Kakade and Yang (2020) showed that the simple plan above finds an $\varepsilon$-optimal policy at this rate. Zurek and Chen (2026) report that it is optimal up to constant factors. For evaluating one policy, TD itself reaches the best rate $\vert\mathcal S\vert/((1-\gamma)^3\varepsilon^2)$, while Q-learning needs $\vert\mathcal S\vert\vert\mathcal A\vert/((1-\gamma)^4\varepsilon^2)$, one factor more (Li, Cai, Chen et al., 2024; Chapter 28).

**Where do the powers come from?** *An informal argument.* The $\varepsilon^2$ is the usual law of averages: ten times more accuracy costs a hundred times more samples. For the discount, first be careless. Values are at most $1/(1-\gamma)$ if the rewards are at most 1. So the estimate of one averaged backup from $N$ samples has an error of about $\frac1{(1-\gamma)\sqrt N}$. The simulation lemma multiplies this with $\frac1{1-\gamma}$, for the number of steps over which errors add up. Setting $\frac1{(1-\gamma)^2\sqrt N}=\varepsilon$ gives $N=\frac1{(1-\gamma)^4\varepsilon^2}$. This is one power too many.

The waste lies in the assumption that every step is as uncertain as possible. Recall the recursion for the variance of the return from the section on Monte Carlo. Written out, it says that the variances of the single steps, with the weights $\gamma^{2t}$, sum to the variance of the whole return. This is at most $1/(1-\gamma)^2$. If every step had the maximal variance $1/(1-\gamma)^2$, the sum would be about $1/(1-\gamma)^3$, which is impossible. So the steps cannot all be bad. A proof that uses the actual variances (Bernstein's inequality in place of Hoeffding's) saves exactly this factor. Q-learning loses it again, because it takes a maximum over noisy estimates while it learns.

The laboratory tests the bound for TD and the rate of planning. The problem has 20 states and 4 features, with $\gamma=0.9$.

| step $\alpha$ | measured long-run error | error divided by $\alpha$ | bound |
|---:|---:|---:|---:|
| 0.04 | 0.0616 | 1.54 | 3.03 |
| 0.02 | 0.0284 | 1.42 | 1.08 |
| 0.01 | 0.0139 | 1.39 | 0.46 |
| 0.005 | 0.0064 | 1.28 | 0.20 |

Half the step gives about half the error, as predicted. The bound is 30 to 50 times too large. It uses $\lambda=0.0392$, while the matrix $A$ in fact pulls with a strength of at least 0.393.

For planning, the error of the values, multiplied with $1-\gamma$, falls from 0.0139 with 10 samples per pair to 0.0018 with 640 samples. That is a factor of 7.7 for 64 times the data, close to the $\sqrt{64}=8$ of the theory. The *policy* is almost always right with 40 samples already. (At 160 samples, one of the ten random runs prefers an action that is minimally worse.) These random problems are easy, because the state is forgotten after a few steps. The cube of $1/(1-\gamma)$ describes the worst case, and at $\gamma=0.99$ the errors here are even smaller.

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

TD moves towards $\theta_{\mathrm{TD}}=A^{-1}b$ in small steps and needs a step size. Why not estimate $A$ and $b$ and solve the system? This is **least-squares TD** (LSTD; Bradtke and Barto, 1996; Boyan, 2002). From $n$ recorded transitions $(s_i,r_i,s_i')$ calculate

```math
\hat A=\frac1n\sum_{i=1}^n\phi(s_i)\big(\phi(s_i)-\gamma\phi(s_i')\big)^\top,\qquad\hat b=\frac1n\sum_{i=1}^n\phi(s_i)r_i,\qquad\hat\theta=\hat A^{-1}\hat b .
```

*By hand,* with one feature as before, $\phi(F)=2$ and $\phi(L)=1$. The careful robot has recorded four steps: full to full, full to low, low to full, full to full, with the rewards $7,7,0,7$. The contributions to $\hat A$ are $2(2-1.6)=0.8$, then $2(2-0.8)=2.4$, then $1(1-1.6)=-0.6$, and 0.8. They sum to 3.4. Those to $\hat b$ are $14,14,0,14$, with the sum 42. So $\hat\theta=42/3.4=12.4$. With more data it tends to 10.77.

LSTD has no step size and uses every sample fully. It converges to the TD solution, not to the best fit of the values. The price is memory and time. It stores a $k\times k$ matrix and needs on the order of $k^2$ operations per sample, if the inverse is updated directly with the Sherman–Morrison formula. TD needs $k$. So LSTD is attractive for up to a few thousand features and impossible for the millions of weights in a network. With few samples $\hat A$ can be nearly singular, and one adds a small multiple of the identity.

There is a second reading. Fit a linear model that predicts the next features and the reward from the present features by least squares, and then calculate its values exactly. The result is the LSTD solution (Parr et al., 2008). So LSTD is for features what certainty equivalence is for tables. *Least-squares policy iteration* (Lagoudakis and Parr, 2003) uses the same trick with features of state and action, and so extends it to control.

| transitions | LSTD | TD, step 0.003 | step 0.01 | step 0.03 |
|---:|---:|---:|---:|---:|
| 100 | 0.0643 | 0.8673 | 0.5981 | 0.2264 |
| 1,000 | 0.0058 | 0.2125 | 0.0281 | 0.1151 |
| 10,000 | 0.0004 | 0.0048 | 0.0186 | 0.0541 |

The table shows the median squared distance to $\theta_{\mathrm{TD}}$ over 20 runs. LSTD is better by a factor of three to twelve than the best of the three steps. And the best step changes with the amount of data, which is the practical cost of having a step size.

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

Off-policy TD can diverge because it follows no gradient. So let us choose an error whose minimum is the TD solution and follow *its* gradient (Sutton, Maei et al., 2009). The TD solution satisfies $\Phi\theta=\Pi_DT^\pi\Phi\theta$. The natural error is the squared distance of both sides, the *mean squared projected Bellman error*:

```math
\mathrm{MSPBE}(\theta)=\Vert\Phi\theta-\Pi_DT^\pi\Phi\theta\Vert_D^2=(b-A\theta)^\top C^{-1}(b-A\theta),\qquad C=\Phi^\top D\Phi .
```

*The second form step by step.* The weighted projection is $\Pi_D=\Phi C^{-1}\Phi^\top D$. Since $\Phi\theta$ is not changed by the projection, $\Pi_DT^\pi\Phi\theta-\Phi\theta=\Pi_D(T^\pi\Phi\theta-\Phi\theta)=\Phi C^{-1}\Phi^\top D(T^\pi\Phi\theta-\Phi\theta)$. The last factors are $b-A\theta$. So the difference is $\Phi C^{-1}(b-A\theta)$, and its squared length is $(b-A\theta)^\top C^{-1}\Phi^\top D\Phi C^{-1}(b-A\theta)$. The middle $\Phi^\top D\Phi=C$ cancels one inverse.

Note also that $b-A\theta=\mathbb E[\delta\phi]$, the mean TD update. The gradient is

```math
-\tfrac12\nabla\mathrm{MSPBE}=A^\top C^{-1}(b-A\theta)=\mathbb E\big[(\phi-\gamma\phi')\phi^\top\big]\thinspace C^{-1}\thinspace\mathbb E[\delta\phi].
```

This is a product of means. One sample cannot estimate it without bias; it is the double-sampling problem again. The way out is a second weight vector $w$ that slowly learns the last two factors, $w\approx C^{-1}\mathbb E[\delta\phi]$. This is the least-squares prediction of the TD error from the features, so we can learn it by ordinary regression, $w\leftarrow w+\beta(\delta-\phi^\top w)\phi$. With $w$ in hand, one sample is enough:

```math
\begin{aligned}
\text{GTD2:}\quad&\theta\leftarrow\theta+\alpha(\phi-\gamma\phi')(\phi^\top w),\\
\text{TDC:}\quad&\theta\leftarrow\theta+\alpha\big(\delta\phi-\gamma\phi'(\phi^\top w)\big).
\end{aligned}
```

TDC comes from splitting $\mathbb E[(\phi-\gamma\phi')\phi^\top]=C-\gamma\mathbb E[\phi'\phi^\top]$. The part with $C$ cancels $C^{-1}$ and gives the usual TD update $\mathbb E[\delta\phi]$. The rest is a correction. Off-policy, all updates are multiplied by the ratio $\rho_t$.

One can also see the pair $(\theta,w)$ as two players: $\min_\theta\max_w\thinspace w^\top(b-A\theta)-\frac12w^\top Cw$. For fixed $\theta$ the best $w$ is $C^{-1}(b-A\theta)$, and the value of the game is $\frac12\mathrm{MSPBE}$. GTD2 lets $\theta$ go down and $w$ go up. Both methods converge under conditions on the two step sizes (Sutton et al., 2009). Qian and Zhang (2025) revisit an early alternative that needs only one set of parameters and one learning rate. Jin, White and Wang (2026) prove convergence for a regularized variant with eligibility traces and data from one run.

*Emphatic TD* (Sutton, Mahmood and White, 2016) goes another way. It keeps one weight vector and multiplies each update by an emphasis that accumulates past ratios. The states are thereby weighted as if the target policy had visited them, and $A$ becomes positive definite. The price is large, noisy weights.

**Baird's counterexample.** This is the standard test. It has seven states and eight weights. States 1 to 6 have the predictions $2\theta_i+\theta_8$, state 7 has $\theta_7+2\theta_8$. All rewards are zero, so the true values are zero, and $\theta=0$ represents them. The data visit all states equally often. The policy to be judged always goes to state 7, with $\gamma=0.99$. The laboratory calculates the mean updates exactly, without noise. The smallest real part of the eigenvalues of $A$ is −0.2393, and TD drives the largest value from 12 to 677 in 1,000 steps. GTD2 and TDC bring it down to 1.94 in 20,000 steps. Then they almost stand still. The slowest direction has the strength $2.37\times10^{-5}$, so with $\alpha=0.01$ it needs about $1/(0.01\cdot2.37\times10^{-5})\approx4$ million steps to shrink by the factor $e$. Gradient-TD does not diverge, but it can be very slow. This is one reason why it is rare in deep reinforcement learning.

### Target networks, regularization and deep TD, 2023–2026

Deep Q-learning uses another remedy. A copy of the network, the **target network**, is kept frozen for $K$ steps and supplies the values in the targets. Then it is replaced by the current network. What does this change?

Let $\bar\theta$ be the frozen parameters. During one period we solve an ordinary regression with fixed targets, and this is always stable. With $K=1$ we have TD. With $K\to\infty$ the regression is solved completely; this is called *fitted* evaluation. With linear features and a penalty $\lambda\Vert\theta\Vert^2$ on the weights, the solution is

```math
\bar\theta\mapsto(C+\lambda I)^{-1}\Phi^\top D\big(r_\pi+\gamma P_\pi\Phi\bar\theta\big).
```

This map is applied once per period. The sequence converges for every start exactly if the matrix $\gamma(C+\lambda I)^{-1}\Phi^\top DP_\pi\Phi$ has only eigenvalues of size below 1.

*By hand,* for the two-state example with updates in state 1 only: $C=1$, and the target is $2\gamma\bar\theta$. So the map is $\bar\theta\mapsto\frac{2\gamma}{1+\lambda}\bar\theta$. Without a penalty and with $\gamma=0.9$, the value grows by the factor 1.8 per period. **A target network alone does not repair the deadly triad.** With $\lambda=1$ the factor is 0.9, and the value shrinks. What the target network does is change the question. The behaviour no longer depends on the eigenvalues of the unsymmetric matrix $A$, but on whether a regression followed by a discount is a contraction. This can be influenced, by regularization and by good conditioning. The price of the penalty is a bias towards zero.

| penalty $\lambda$ | $K=1$ | $K=10$ | $K=1000$ |
|---:|---:|---:|---:|
| 0 | 1.040 | 1.321 | 1.800 |
| 0.5 | 1.015 | 1.108 | 1.200 |
| 1 | 0.990 | 0.935 | 0.900 |

The entries are growth factors per period, for steps of size 0.05. Below 1 the method converges, above 1 it diverges. A longer period makes both the convergence and the divergence clearer.

**What the papers report.** Zhang, Yao and Whiteson (2021) prove convergence for linear methods with a target network *and* a ridge penalty, for a special form of the target update with projections. Fellows, Smith and Whiteson (2023) conclude that infrequent target updates can soften the effect of a badly conditioned TD matrix, and that with regularity conditions and a well-chosen period, convergence is possible even off-policy with nonlinear functions. Gallici et al. (2024) prove that regularization such as LayerNorm can make TD converge without a target network and without a replay memory. Their algorithm PQN runs many environments in parallel; they report results competitive with Rainbow on Atari and up to 50 times the speed of traditional DQN. Lim and Lee (2025) show for linear features that $n$-step TD converges off-policy if $n$ is large enough. This fits the picture: the factor $\gamma^n$ weakens the feedback. Van Hasselt et al. (2018) studied when the triad does harm in deep Q-networks in practice. We read the abstracts of these papers and repeated none of the experiments.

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

## Partial observability and belief states

### The robot with an unreliable lamp

So far the robot knew its battery. Now it sees only a lamp. If the battery is low, the lamp is red with probability 0.8. If it is full, the lamp is red with probability 0.1 all the same. The robot sees the lamp each morning and does not know the truth.

A rule that looks only at the lamp throws information away. Red after a night of charging is probably a false alarm, because charging always fills the battery. Red after a day of deliveries is a serious warning. So the past matters. Must the robot then remember its whole life? No. One number is enough: the probability $b$ that the battery is low, given everything seen and done so far. In general, the **belief state** is the vector $b_t(s)=P(s_t=s\mid\text{all observations and actions so far})$.

The belief is updated in two steps. *Predict:* move the probabilities forward with the transition model of the chosen action. *Correct:* multiply with the probability of the new observation and normalize, which is Bayes' rule:

```math
b'(s')=\frac{P(o\mid s')\sum_sP(s'\mid s,a)\thinspace b(s)}{\sum_{u}P(o\mid u)\sum_sP(u\mid s,a)\thinspace b(s)}.
```

*By hand.* The robot is sure that the battery is full and delivers. In the evening it is low with probability $1/2$. If the lamp is red next morning, the probability of a low battery is $\frac{0.8\cdot0.5}{0.8\cdot0.5+0.1\cdot0.5}=0.889$. If it is green, it is $\frac{0.2\cdot0.5}{0.2\cdot0.5+0.9\cdot0.5}=0.182$.

### Why the belief is a proper state

The next belief depends on the present belief, the action and the next observation. The probability of the next observation depends only on the present belief and the action. The mean reward is $\sum_sb(s)R(s,a)$. So the belief itself is a Markov state, and a POMDP is an ordinary MDP whose states are beliefs. All results of this chapter hold for it. This is why the belief is called a *sufficient statistic*: for decisions, nothing else about the past is needed.

The difficulty is the size. Beliefs are continuous. With two hidden states they fill a line, with 100 hidden states a space of 99 dimensions. There is some structure: for a finite horizon the best value is the largest of finitely many linear functions of $b$. (Fix a complete plan, that is, an action for every possible sequence of observations. Its value is a mean over the hidden start state, so it is linear in $b$. The best value is the maximum over the plans.) But the number of plans explodes, and finding exact solutions is intractable for large problems.

### What the robot should do

For one hidden bit, a grid over $b$ is enough. The program runs value iteration on 1,001 beliefs and compares three rules by simulation.

```python
# A robot that sees its battery only through an unreliable lamp.
import numpy as np
RED = np.array([0.1, 0.8])               # P(lamp red | full), P(red | low)

def after_step(b, a):
    """Probability of low after the action; b = P(low) before it, robot alive."""
    if a == CHARGE:
        return 0.0, 0.0                  # surely full, no risk of ending
    end = 0.5 * b                        # low, and the battery dies on the way
    low = 0.5 * (1 - b) + 0.5 * b        # full turned low, or low that came back
    return low / (1 - end), end

def look(b, red):
    """Bayes' rule for the lamp."""
    like = RED if red else 1 - RED
    p = like[0] * (1 - b) + like[1] * b
    return like[1] * b / p, p

grid = np.linspace(0, 1, 1001)
v = np.zeros(1001)
def backup(b, a, v):
    reward = 0.0 if a == CHARGE else 7 * (1 - b) + 3 * b
    b2, end = after_step(b, a)
    future = 0.0
    for red in (True, False):
        b3, p = look(b2, red)
        future += p * np.interp(b3, grid, v)
    return reward + GAMMA * (1 - end) * future
for sweep in range(80):
    q = np.array([[backup(b, a, v) for a in (DELIVER, CHARGE)] for b in grid])
    v = q.max(1)
limit = grid[(q[:, CHARGE] > q[:, DELIVER]).argmax()]
print("charge if P(low) exceeds %.2f; value at P(low)=0: %.2f, at 1: %.2f"
      % (limit, v[0], v[-1]))
print("lamp after a delivery from full: red -> %.3f, green -> %.3f"
      % (look(0.5, True)[0], look(0.5, False)[0]))

def simulate(rule, n=20_000, horizon=60, seed=0):
    """Average discounted return of a rule that sees the belief and the lamp."""
    rng = np.random.default_rng(seed)
    s, b = np.zeros(n, int), np.zeros(n)
    red, G = np.zeros(n, bool), np.zeros(n)
    for t in range(horizon):
        go, luck, on = rule(b, red), rng.random(n) < 0.5, s != END
        gain = np.where((s == L) & ~luck, -1.0, 7.0)
        G += GAMMA ** t * np.where(on & go, gain, 0.0)
        moved = np.where(luck, s, np.minimum(s + 1, END))
        s = np.where(on, np.where(go, moved, F), END)
        red = rng.random(n) < RED[np.minimum(s, L)]
        prior = np.where(go, 0.5 / (1 - 0.5 * b), 0.0)
        like = np.where(red, RED[1], 1 - RED[1])
        other = np.where(red, RED[0], 1 - RED[0])
        b = like * prior / (like * prior + other * (1 - prior))
    return G.mean(), G.std() / np.sqrt(n)
print("belief rule:       %.2f +- %.2f" % simulate(lambda b, red: b <= limit))
print("trust the lamp:    %.2f +- %.2f" % simulate(lambda b, red: ~red))
print("ignore everything: %.2f +- %.2f" % simulate(lambda b, red: b >= 0))
```

| rule | mean discounted reward |
|---|---:|
| battery visible, careful (exact) | 25 |
| belief rule: charge if $P(\text{low})>0.35$ | 22.09 |
| trust the lamp: charge if red | 21.65 |
| always deliver | 15.00 |

The standard errors are at most 0.05. The threshold of 0.35 is far below $1/2$, because the two possible mistakes have different prices. We can almost find it by hand. Suppose the battery became visible after the next step. Delivering would then be worth 25 if it is full and $3+0.4\cdot20=11$ if it is low. Charging is worth 20 in both cases. Delivering is better as long as $25-14b>20$, so for $b< 0.357$. This shortcut is called **QMDP**. It is cheap, but it never pays for information, because it believes that all doubt disappears tomorrow.

And paying for information can be right. Suppose there were a third action, "measure the battery for half a euro". In an MDP such an action would be pointless. In a POMDP it can be optimal, although its own reward is negative.

### Deep learning: memory instead of beliefs

For a robot with cameras nobody can write down $P(o\mid s)$. Networks therefore use some memory of the past as a substitute for the belief. A stack of the last few pictures shows velocities. A recurrent network carries a hidden state along. A Transformer reads a window of the history. Chapter 152 shows this for vision, and Chapter 30 for sequence models.

For values, a poor state has a particular consequence, which we have already measured in the cue world. TD copies the value of the *described* state into its predecessors, and with it the mixture of different hidden situations. Longer returns depend less on this. So with partial observability one prefers a large $n$ or $\lambda$, together with a better memory.

## Value estimation in practice

### Common errors, tried out on the robot

Most problems with critics are not deep. They are errors in five lines of code: the wrong next state, a missing flag, a shifted array. It helps to know what each of them does to the numbers. The next program trains the same table with TD(0) in five versions. There are 32 robots in parallel, with a time limit of five steps, after which the environment resets itself. The careful robot never terminates, so all its episodes are truncated. The bold robot often terminates.

```python
# Five versions of the same TD(0) learner; only one computes the right target.
import numpy as np

def run(version, policy, limit, steps=60_000, envs=32, seed=0):
    """Batch of robots with a time limit; returns the learned V(full), V(low)."""
    rng = np.random.default_rng(seed)
    V, s = np.zeros(3), np.zeros(envs, int)
    clock, previous = np.zeros(envs, int), np.zeros(envs)
    average, count = np.zeros(3), 0
    for t in range(steps // envs):
        deliver = np.array(policy)[s] == DELIVER
        luck = rng.random(envs) < 0.5
        s2 = np.where(deliver, np.where(luck, s, s + 1), F)
        reward = np.where(deliver, np.where((s == L) & ~luck, -1.0, 7.0), 0.0)
        clock += 1
        terminated = s2 == END
        truncated = (clock == limit) & ~terminated
        done = terminated | truncated
        shown = np.where(done, F, s2)            # automatic reset: a new episode
        nxt, stop, r = s2, terminated, reward
        if version == "limit treated as end":
            stop = done
        if version == "observation after reset":
            nxt = shown
        if version == "end not masked":          # V(end) replaced by V(full)
            nxt = np.where(terminated, F, s2)
            stop = np.zeros(envs, bool)
        if version == "reward shifted by one":
            r, previous = previous, reward
        target = r + GAMMA * np.where(stop, 0.0, V[nxt])
        alpha = 0.5 / (1 + t / 50)
        for state in (F, L):                     # mean TD error of each state
            hit = s == state
            if hit.any():
                V[state] += alpha * (target[hit] - V[state]).mean()
        s, clock = shown, np.where(done, 0, clock)
        if t > steps // envs // 2:
            average += V
            count += 1
    return (average / count)[:2]

VERSIONS = ("correct", "limit treated as end", "observation after reset",
            "end not masked", "reward shifted by one")
print("exact: careful", evaluate([0, 1, 0])[:2], " bold", evaluate([0, 0, 0])[:2])
bugs = {}
for version in VERSIONS:
    a = np.array([run(version, [0, 1, 0], 5, seed=k) for k in range(5)])
    b = np.array([run(version, [0, 0, 0], 5, seed=k) for k in range(5)])
    bugs[version] = (a.mean(0), b.mean(0))
    print("%-24s careful %s  bold %s  (spread over seeds <= %.2f)"
          % (version, np.round(a.mean(0), 2), np.round(b.mean(0), 2),
             max(a.std(0).max(), b.std(0).max())))
```

| version | careful: full, low | bold: full, low |
|---|---:|---:|
| exact values | 25, 20 | 15, 5 |
| correct program | 24.97, 19.98 | 14.98, 5.04 |
| time limit treated as the end | 14.30, 8.56 | 14.26, 4.57 |
| next state read after the reset | 26.49, 21.19 | 15.86, 6.05 |
| value not set to zero at the end | 24.97, 19.98 | 26.98, 23.01 |
| rewards shifted by one step | 25.37, 27.30 | 13.83, 11.70 |

Three observations. The size of an error depends on the task: the careful robot does not notice the missing mask, because it never reaches an end. So a test on one environment proves little. Second, none of the wrong programs crashes or diverges. They all converge calmly to wrong numbers. Third, the wrong time limit does the greatest damage exactly where the policy is best, since only a good robot survives until the limit.

### Vectorised environments and automatic resets

To collect data quickly, one runs many copies of the environment side by side. The arrays then have the shape (time, environments). All formulas stay the same, and each column is a separate stream. A column usually contains the end of one episode and the beginning of another.

When a copy finishes, it is reset automatically. The delicate question is what the program receives as "next observation" in this moment. In Gymnasium 1.1 there are three modes, according to its documentation. In *same-step* mode the returned observation already belongs to the new episode, and the last one of the old episode is found in `info["final_obs"]`. In *next-step* mode the last observation is returned as usual, and the reset happens in the following step. That step is not a real transition and must be left out of the training. In the *disabled* mode the program resets the copies itself. The row "next state read after the reset" in our table is what happens if one mixes up the first two.

The number of copies $N$ and the length $T$ of a rollout play different roles. Together they give the batch size $NT$. The length also limits how far a real reward can travel, because the $\lambda$-return is cut at the end of the rollout and continues with the critic. For $\gamma=0.99$, $\lambda=0.95$ the weights fall by 0.94 per step, so 128 steps lose almost nothing, while 5 steps depend strongly on the critic. There is a second small trap. If all copies start at the same time, they are all at the same age of an episode, and each batch shows only one phase of the task. Starting them at random ages repairs this.

### A neural critic from beginning to end

We put the pieces together in PyTorch: parallel environments, both flags, $\lambda$-returns, normalized targets and a small network. To judge the result we need a task whose exact values are known.

A point moves on a line, $x'=0.9x+0.3\varepsilon$ with standard normal noise $\varepsilon$, and the reward is $1-x^2$. It never ends, but we stop recording after 20 steps. We guess that the value has the form $V(x)=A+Bx^2$ and insert this into the Bellman equation. The mean of $x'^2$ is $0.81x^2+0.09$, so

```math
A+Bx^2=1-x^2+\gamma\big(A+B(0.81x^2+0.09)\big).
```

Comparing the terms with $x^2$ gives $B=-1/(1-0.81\gamma)$, and the constants give $A=(1+0.09\gamma B)/(1-\gamma)$. For $\gamma=0.95$ this is $V(0)=12.58$ and $V(1)=8.24$.

**Normalized targets.** The values may be 10 or 10,000, depending on the reward and on $\gamma$. A network learns badly if its targets are far from the size 1. So we let the network predict $z=(V-m)/\sigma$, where $m$ and $\sigma$ are running estimates of the mean and the spread of the targets. When $m$ and $\sigma$ change to $m'$ and $\sigma'$, all predictions $\sigma z+m$ would jump. To prevent this, we correct the last layer with weight $W$ and bias $c$ at the same moment:

```math
W'=\frac{\sigma}{\sigma'}W,\qquad c'=\frac{\sigma c+m-m'}{\sigma'} .
```

Then $\sigma'(W'h+c')+m'=\sigma(Wh+c)+m$, so no prediction changes. This is the idea of *Pop-Art* (van Hasselt et al., 2016).

```python
# A neural critic: vectorised rollouts, lambda-returns, normalised targets.
import numpy as np
import torch
torch.set_num_threads(1)                         # small network: one thread is faster

def gae_batch(rewards, values, next_values, terminated, truncated, gamma, lam):
    """All arrays have shape (time, environments)."""
    adv = np.zeros_like(rewards)
    later = np.zeros(rewards.shape[1])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] - values[t]
        delta += gamma * next_values[t] * (1.0 - terminated[t])
        go_on = 1.0 - np.maximum(terminated[t], truncated[t])
        later = delta + gamma * lam * go_on * later
        adv[t] = later
    return adv

G2, RHO, SIGMA, LIMIT = 0.95, 0.9, 0.3, 20
B = -1 / (1 - G2 * RHO ** 2)                       # V(x) = A + B x^2, derived below
A = (1 + G2 * B * SIGMA ** 2) / (1 - G2)

def train(limit_is_end, seed, updates=150, T=32, N=16):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.Tanh(),
                              torch.nn.Linear(32, 32), torch.nn.Tanh(),
                              torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    mean, std = 0.0, 1.0                           # statistics of the targets
    def value(x):
        with torch.no_grad():
            z = net(torch.tensor(x, dtype=torch.float32)[..., None])[..., 0]
        return z.numpy() * std + mean
    x, clock = rng.normal(size=N), rng.integers(LIMIT, size=N)
    for update in range(updates):
        X, X2, Rw, Tr = (np.zeros((T, N)) for _ in range(4))
        for t in range(T):
            X[t], Rw[t] = x, 1 - x ** 2
            x = RHO * x + SIGMA * rng.normal(size=N)
            X2[t] = x                              # the state before any reset
            clock += 1
            Tr[t] = clock >= LIMIT
            x = np.where(Tr[t] > 0, rng.normal(size=N), x)
            clock = np.where(Tr[t] > 0, 0, clock)
        term = Tr if limit_is_end else np.zeros_like(Tr)
        old = value(X)
        target = old + gae_batch(Rw, old, value(X2), term, Tr, G2, 0.9)
        # New statistics; rescale the last layer so that no prediction changes.
        m2 = 0.9 * mean + 0.1 * target.mean()
        s2 = max(np.sqrt(0.9 * std ** 2 + 0.1 * target.var()), 1e-2)
        with torch.no_grad():
            net[-1].weight *= std / s2
            net[-1].bias.copy_((std * net[-1].bias + mean - m2) / s2)
        mean, std = m2, s2
        xs = torch.tensor(X.ravel(), dtype=torch.float32)[:, None]
        ys = torch.tensor((target.ravel() - mean) / std, dtype=torch.float32)
        for epoch in range(4):
            for idx in torch.randperm(T * N).split(128):
                loss = ((net(xs[idx])[:, 0] - ys[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    points = np.array([0.0, 0.5, 1.0])
    fit = 1 - (target - value(X)).var() / target.var()
    return value(points), fit

points = np.array([0.0, 0.5, 1.0])
print("exact values at x = 0, 0.5, 1:", np.round(A + B * points ** 2, 2))
critic = {}
for limit_is_end in (False, True):
    runs = [train(limit_is_end, seed) for seed in range(5)]
    v = np.array([r[0] for r in runs])
    critic[limit_is_end] = v.mean(0), v.std(0), np.mean([r[1] for r in runs])
    print("limit treated as end: %-5s values %s +- %s, explained variance %.2f"
          % (limit_is_end, np.round(v.mean(0), 2), np.round(v.std(0), 2),
             critic[limit_is_end][2]))
```

| program | $V(0)$ | $V(0.5)$ | $V(1)$ | explained variance |
|---|---:|---:|---:|---:|
| exact | 12.58 | 11.50 | 8.24 | |
| correct | 12.51 ± 0.58 | 11.55 ± 0.41 | 8.25 ± 0.71 | 0.62 |
| time limit treated as the end | 6.06 ± 0.27 | 5.39 ± 0.30 | 2.99 ± 0.69 | 0.54 |

The plus-minus is the standard deviation over five seeds. The wrong program predicts half of the true value. The **explained variance** in the last column is the usual number on the dashboard: one minus the variance of the errors divided by the variance of the targets. It hardly differs between the two programs. It cannot reveal the mistake, because it compares the critic with targets that contain the same mistake, and because a constant offset does not change a variance.

### Judging a critic

What does reveal it? *A return that does not use the critic.* Take fresh episodes of the current policy, record them until a true end or for several effective horizons, calculate the discounted return, and compare it with the prediction at the start. Look at the mean difference, not only at the spread, and draw the predictions against the returns in groups.

The TD error alone is a bad measure, and we can say how bad. Let the critic have the error $e=v-v_\pi$ in each state. The mean TD error in a state is $(T^\pi v-v)(s)$. Since $v_\pi=T^\pi v_\pi$, it equals $-\big((I-\gamma P_\pi)e\big)(s)$. For a constant error $c$ in all states this is $-(1-\gamma)c$. So a critic that is too high by 10 everywhere shows a mean TD error of only −0.1 at $\gamma=0.99$. Read in the other direction: a small mean TD error of size $\eta$ guarantees only an error of the values below $\eta/(1-\gamma)$.

A good order of tests is this. First, test the target function alone with tiny arrays whose results you know, such as the example with $(2.6,10)$. Second, train the critic with a *fixed* policy on a problem with known values. Third, compare with fresh returns. Fourth, change $\gamma$: with $\gamma=0$ the critic must predict the mean next reward, which is easy to check. Only then should the policy start to change.

### Reward scale, centring and clipping

**Scaling.** Many programs divide the rewards by a running estimate of the spread of the discounted return. The mean should not be subtracted from the rewards in an episodic task, because this would add a constant per step and could change the best policy. For the same reason, a normalized reward must not be mixed with an unnormalized one in one memory, if the scale changes over time.

**Centring.** In a continuing task the constant is harmless for the decisions but bad for learning. By the Laurent expansion, all values contain the large common part $g_\pi/(1-\gamma)$. TD needs a long time to learn this common number, and meanwhile the differences between the states are wrong. *Reward centring* (Naik et al., 2024) subtracts an estimate of the mean reward. We try it with the careful robot, $\gamma=0.99$, with and without 100 euros of additional fixed pay per day.

```python
# A large constant in the reward slows TD down; subtracting the average repairs it.
import numpy as np

def continuing(offset, centred, steps, gamma=0.99, alpha=0.05, seed=0):
    """Careful robot without end; error of V(full) - V(low) and of V(full)."""
    rng = np.random.default_rng(seed)
    exact = evaluate([DELIVER, CHARGE, 0], gamma)[:2] + offset / (1 - gamma)
    V, s, mean = np.zeros(2), F, 0.0
    for t in range(steps):
        r = offset + (7.0 if s == F else 0.0)
        s2 = L if (s == F and rng.random() < 0.5) else F
        delta = r - mean + gamma * V[s2] - V[s]
        V[s] += alpha * delta
        if centred:
            mean += 0.01 * delta
        s = s2
    level = V + mean / (1 - gamma)
    return abs((V[0] - V[1]) - (exact[0] - exact[1])), abs(level - exact).max()

for offset in (0.0, 100.0):
    for centred in (False, True):
        for steps in (2_000, 20_000):
            e = np.mean([continuing(offset, centred, steps, seed=k)
                         for k in range(10)], axis=0)
            print("offset %5.0f, centred %-5s, %6d steps: gap error %5.2f, "
                  "level error %8.2f" % (offset, centred, steps, e[0], e[1]))
```

| fixed pay | centred | error of $V_F-V_L$ after 2,000 steps | after 20,000 steps |
|---:|---|---:|---:|
| 0 | no | 1.51 | 0.29 |
| 0 | yes | 0.25 | 0.27 |
| 100 | no | 32.75 | 0.49 |
| 100 | yes | 0.25 | 0.27 |

The true difference is 4.7. With the fixed pay and without centring, the learned difference is still useless after 2,000 steps, although the fixed pay is irrelevant for every decision. With centring, the pay plays no role at all. (The remaining error of 0.27 is the noise of the constant step size.) The authors report the same tendency, an advantage that grows as $\gamma$ approaches 1.

**Clipping.** Limiting the rewards to $[-1,1]$ keeps gradients small and was used for Atari games. But it changes the task: a treasure of 100 and a coin of 1 become equal. Better alternatives keep the order of outcomes, for example a normalization of the targets as above, or a squashing function such as the logarithm that is undone when the critic is read. Note one catch: with a nonlinear squashing function, the mean of the transformed targets is not the transformed mean, so for noisy returns the critic becomes biased. Predicting a distribution over bins avoids this (Chapter 28).

### Choosing $\gamma$, $\lambda$ and the length

Begin with the task and not with a default. How many steps lie between a decision and its last important consequence? The effective horizon $1/(1-\gamma)$ should be at least of this size. A robot that is controlled 50 times per second and must plan two seconds ahead needs $\gamma\ge0.99$. If you change the control rate, change $\gamma$: with twice as many steps per second, $\sqrt\gamma$ gives the same discount per second.

A smaller $\gamma$ than the task demands can still help learning when data are few. It lowers the variance and the danger of adding up errors, at the price of a wrong objective. Amit, Meir and Ciosek (2020) show for several TD methods that a reduced discount is equivalent to an explicit regularization term. For $\lambda$, values from 0.9 to 0.97 are common with a fresh critic for each batch. Lower values need a critic that deserves trust.

## Recent work, 2024 to December 2026

The equations of this chapter are more than thirty years old, but the question how best to estimate values is open again. We group the recent works by the question they ask. Everything here is reported from the abstracts. Many of the works of 2026 are preprints without review, and we repeated none of the experiments.

**Can deep networks learn from a stream, without a memory?** Elsayed et al. (2024) observed that classical online methods with deep networks, and also PPO, SAC and DQN when they are adapted to a stream, often fail. They call this the stream barrier. Their recipe Stream-X combines normalized signals, stabilized representations and controlled step sizes, and they report results that are often on a par with batch methods. Elelimy and White (2026) study eligibility traces in this setting. They show that adaptive step sizes per parameter have to be part of the trace itself if the forward and the backward view are to remain equal, and that the steps of common optimizers such as Adam have no online backward view.

**What happens inside TD with networks?** Karimi, Sutton and Sharifnassab (2026) look at the state that follows the updated one. An update also moves the prediction of the successor, and this prediction is part of the target. They show for simple chains that the successor's error can thereby amplify itself, and propose a method that suppresses this shift. It is the mechanism of our two-state example, seen in large networks. Li et al. (2026) analyse how a two-layer network learns useful features through TD in a constructed family of problems. Kumar et al. (2021) had shown earlier that repeated regression onto the network's own targets can lower the rank of the learned features. Dohare et al. (2023) found in continual supervised learning that networks gradually lose the ability to learn new things, a *loss of plasticity*. This is a concern for critics, whose targets change all the time.

**Classification instead of regression.** Farebrother et al. (2024) replace the squared error of the critic by a cross-entropy over bins of the value and report better performance and scaling in many domains. Chapter 28 treats the method.

**Which return is best?** Daley, White and Machado (2024) prove that weighted averages of $n$-step returns have a strictly lower variance than a single $n$-step return with the same contraction. This supports $\lambda$-returns and suggests cheap averages of only two returns. Daley, Machado and White (2024) show that weights which favour recent events guarantee convergence, and construct a case in which other weights diverge even with a table and on-policy data. Pan and Schölkopf (2026) explain the smaller variance of TD by the larger number of independent paths that it combines, in agreement with our walk and fan worlds.

**Long horizons.** Park et al. (2025) argue that the length of the horizon is a main obstacle when offline methods are given more data, because bootstrapped errors add up over many steps, and that shorter effective horizons help. *Transitive* reinforcement learning (Park et al., 2025) combines values like a binary tree: the way from A to C goes over a middle state B. It needs in principle on the order of $\log T$ combinations for a path of length $T$, compared with $T$ in TD. It applies to problems of reaching goals. *Temporal difference flows* (Farebrother et al., 2025) apply the Bellman idea to a whole distribution. They learn a generative model of the states visited in the future, by flow matching with targets that bootstrap, and report accurate models at more than five times the horizon of earlier methods.

**Values for language models.** In the training of reasoning models, one answer is one episode, and the reward often comes only at the end. The value of a half-finished answer is hard to learn. Kazemnejad et al. (2024) find that value networks in such tasks barely beat a random guess when they compare alternative steps. Their VinePPO estimates the value by writing several continuations from the same point, a Monte Carlo estimate that is possible because a text can be continued from any place. Gong et al. (2026) apply the advantage estimate to segments of the text instead of single tokens. The common topic is the one of this chapter: a poor critic makes short returns useless.

**Theory.** Zhong and Ye (2026) report exponential lower bounds for Howard's policy iteration on deterministic problems. Qiao et al. (2026) propose a rule for changing several states at once that keeps a polynomial bound on such problems. Lee (2026) analyses why the best action in value iteration is found long before the values have converged, as in our table for the robot. Zurek and Chen (2026) settle the number of samples for planning up to constant factors, for discounted and for average reward.

## Implementation laboratory

This program collects the methods of the chapter on a small grid. The agent walks on 4 by 4 squares to a goal in the corner. Each step costs 0.04, the goal brings 1, and with probability 0.2 the agent slips sideways. The first half calculates: value iteration, policy iteration and the contraction. The second half learns the values of the best policy from 3,000 episodes with Monte Carlo, TD(0) and TD(0.8), all with the step size 0.02. At the end stands the function `gae`, which handles both kinds of ending.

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

Value iteration needs 40 sweeps, policy iteration two rounds, and both find the same values. The measured contraction ratio is 0.62, below $\gamma=0.95$. The largest errors of the learned values are 0.051 for Monte Carlo, 0.076 for TD(0) and 0.056 for TD(0.8). Do not conclude that Monte Carlo is better here. It is a single run, and all three share one step size, which suits them differently, as the experiment above has shown.

### Trace a stochastic transition and an episode boundary

This last example combines a random transition, an end and the order of updates. There are two states, A and B, and an end. From A the only action pays 4 and ends with probability $1/4$. Otherwise it leads to B with the reward 0. From B the only action pays 2 and ends. The discount is $1/2$. We start with the estimates $V(A)=V(B)=0$.

In a *synchronous* sweep all states use the old table. For A we get $\frac14\cdot4+\frac34\cdot\frac12\cdot0=1$, for B we get 2. The result is $(1,2)$. The second sweep knows $V(B)=2$ and gives A the value $1+\frac34\cdot\frac12\cdot2=1.75$. An *in-place* sweep that visits B first already has the new value 2 when it comes to A, and reaches $(1.75,2)$ in one sweep. So the order of the updates matters for the speed, and it is good to go backwards from the end. Two details are easy to get wrong. The reward 4 on the way to the end counts; only the value after the end is zero. And if the process can return to earlier states, no order finishes in one sweep, and we need repetition or a linear system.

**First visit versus every visit.** Let one episode visit A, B, A and then end, with the rewards $0,1,2$ and the discount $1/2$. Working backwards, the returns are 2 for the last visit to A, $1+\frac12\cdot2=2$ for B and $0+\frac12\cdot2=1$ for the first visit to A. First-visit Monte Carlo uses only the 1 for A. Every-visit Monte Carlo uses 1 and 2. A program that walks backwards and marks the first A that *it* meets would take the wrong one, namely the last visit in time.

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

The assertions check the three sweeps. They are the kind of small test that should stand next to every implementation of a target.

## Interview questions with model answers

**"Derive the Bellman equation for $V^\pi$."** The return satisfies $G_t=r_{t+1}+\gamma G_{t+1}$. Take the mean, given $s_t=s$. The mean reward is $\sum_a\pi(a\mid s)R(s,a)$. For the rest, average over the next state; by the Markov property the mean of $G_{t+1}$ from $s'$ is $V^\pi(s')$. This gives $V^\pi(s)=\sum_a\pi(a\mid s)[R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')]$. Name the two ingredients: linearity of the mean and the Markov property.

**"Why does value iteration converge?"** The optimality operator brings any two tables closer together by at least the factor $\gamma$, measured by the largest difference. An operator that shrinks distances has exactly one fixed point, here $V^\ast$, and repeating it leads there from every start, with an error of at most $\gamma^k$ times the first one.

**"TD versus Monte Carlo?"** Monte Carlo uses the complete return. It is right on average, noisy, has to wait for the end, and does not need the Markov property. TD uses one reward and its own estimate of the next value. It is biased while the estimate is wrong, less noisy, and learns after each step. It gains when different paths share states and the state is a complete description. If paths never meet, both give the same batch result. If the state is incomplete, TD stays wrong. $n$-step returns and TD($\lambda$) lie between them.

**"What goes wrong if you treat time-limit truncation as termination?"** The target lacks the value of the last state. The critic learns that the world ends at the limit, and all values are pulled towards zero, most of all for good policies that survive until the limit. The same state also gets different targets at different ages. Bootstrap from the last state before the reset. If the limit is truly part of the task, treat it as the end and give the remaining time as an input.

**"Explain GAE and the role of $\lambda$."** It is the average of the $n$-step advantage estimates with the weights $(1-\lambda)\lambda^{n-1}$. This equals the sum of the TD errors with the weights $(\gamma\lambda)^l$, so one backward pass calculates it. With $\lambda=0$ we rely on the critic, with little noise. With $\lambda=1$ we use the full return minus the prediction. Then there is no bias from the critic, but more noise. At true ends the value is zero, and at every boundary between episodes the sum stops.

**"Why is semi-gradient TD not gradient descent?"** The target contains the parameters, but the update treats it as a constant. In general there is no fixed error function whose gradient this is. For linear functions the mean update is $b-A\theta$ with an unsymmetric matrix $A$, while a gradient field would need a symmetric one. On-policy it converges nevertheless. Off-policy it can diverge.

**"Write the Bellman equation for a fixed policy and for the optimal values. How are they used?"** *(Reported: DRW, PracHub, 2025, in our wording.)* For a fixed policy the right side averages over the actions, $V^\pi=T^\pi V^\pi$. It is a linear system and is used for *evaluation*. For the optimal values a maximum stands in place of the average, $V^\ast=T^\ast V^\ast$. It is not linear and is used for *improvement*: act greedily with respect to the values. Policy iteration alternates both steps, value iteration merges them.

**"How does an actor-critic method use the Bellman equation?"** *(Reported: XPeng, PracHub, 2025, in our wording.)* The critic is trained so that both sides of the equation agree on sampled steps, that is, towards $r+\gamma V(s')$ or a longer mixture. The remaining difference, the TD error, is a sample of the advantage of the chosen action if the critic is right, because the mean of $r+\gamma V^\pi(s')-V^\pi(s)$ is $Q^\pi(s,a)-V^\pi(s)$. The actor increases the probability of actions with a positive advantage.

**"Compare on-policy and off-policy learning. Where does PPO belong?"** *(Reported: XPeng, PracHub, 2025, in our wording.)* On-policy methods learn from data of the present policy. They are simple and stable, but old data must be thrown away. Off-policy methods can use old data and data of others. They need fewer interactions but have to handle ratios, or restrict themselves to one-step targets, and they are in danger of divergence. PPO is on-policy. It uses each batch for a few epochs with a ratio between the new and the old policy, which is limited, and then collects new data.

**"What is a Markov decision process? Give an example from your work."** *(Listed on PracHub, 2026, without a company, in our wording.)* States, actions, transition probabilities, rewards and a discount, with the condition that the next state and reward depend only on the present state and action. A good answer then examines the state of a real example: which quantity is missing, and how would one notice? If the prediction error of a model falls when the previous observation is added, the state was not complete.

## Hard interview questions with worked answers

Interviews on reinforcement learning at research laboratories usually begin with the Bellman equations. Then they test whether you can prove the standard results and whether you see the assumptions behind them. Try each question on paper before you read the answer.

**Q1 (math). "Prove that the Bellman optimality operator is a contraction, and say how many iterations value iteration needs."** Let $(TV)(s)=\max_a[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')]$. Take two tables $V$ and $W$. Two maxima differ by at most the largest difference of their arguments: $\vert\max_af(a)-\max_ag(a)\vert\le\max_a\vert f(a)-g(a)\vert$. The rewards cancel, so

```math
\vert(TV)(s)-(TW)(s)\vert\le\max_a\gamma\sum_{s'}P(s'\mid s,a)\vert V(s')-W(s')\vert\le\gamma\Vert V-W\Vert_\infty .
```

By Banach's fixed-point theorem there is exactly one fixed point $V^\ast$, and $\Vert V_k-V^\ast\Vert_\infty\le\gamma^k\Vert V_0-V^\ast\Vert_\infty$. For rewards between 0 and $R_{\max}$ and the start $V_0=0$, the first error is at most $R_{\max}/(1-\gamma)$. To reach the error $\epsilon$ we need

```math
k\ge\frac{\ln\big(R_{\max}/(\epsilon(1-\gamma))\big)}{\ln(1/\gamma)}\approx\frac1{1-\gamma}\ln\frac{R_{\max}}{\epsilon(1-\gamma)} .
```

For $\gamma=0.99$, $R_{\max}=1$ and $\epsilon=0.01$ these are 917 sweeps. The factor $1/(1-\gamma)$ is the effective horizon (Q3). It appears in almost every bound of the field.

**Q2 (math). "Why does policy iteration terminate in finitely many steps?"** Each round evaluates the policy exactly and then acts greedily. The new policy is at least as good in every state (policy improvement theorem). If the value did not grow in any state, the old values would satisfy the optimality equation, and the policy was already optimal. So before the end, the value of some state strictly grows and none falls. No policy can therefore appear twice. There are only $\vert\mathcal A\vert^{\vert\mathcal S\vert}$ deterministic policies, so the method stops. This argument gives a huge bound; in practice fewer than ten rounds are common (Q11). A detail for programs: with ties, two equally good policies can alternate because of rounding errors. Keep the old action unless a new one is better by more than a small tolerance.

**Q3 (depth). "What does the discount factor mean, and what is the effective horizon of $`\gamma=0.99`$?"** There are three readings. *Mathematically*, it makes infinite sums finite and the operator a contraction. *As a probability*, it is the chance that the world continues after each step; then the mean remaining life is $1/(1-\gamma)$, which is 100 steps here and 1,000 for 0.999. *In practice*, it is a dial between bias and variance. A smaller $\gamma$ gives calmer targets and faster learning but a more short-sighted goal. So it is often a setting of the algorithm and not a part of the task. A reward after 100 steps counts $0.99^{100}=0.37$, and one after 500 steps only 0.0066. If the important consequences come after thousands of steps, we need a $\gamma$ very close to 1, with the noise that this brings, or actions that last longer.

**Q4 (math). "Prove that potential-based reward shaping does not change the optimal policy."** Add $\gamma\Phi(s')-\Phi(s)$ to each reward, with $\Phi=0$ at the end of an episode. Along any path, $\sum_t\gamma^t(\gamma\Phi(s_{t+1})-\Phi(s_t))=-\Phi(s_0)$, because neighbouring terms cancel. So $Q'^\pi(s,a)=Q^\pi(s,a)-\Phi(s)$ for every policy. The subtracted number does not depend on the action, so the best action stays the best. Ng, Harada and Russell (1999) introduced this form and also showed that, without knowledge of the transitions and rewards, it is the only additional reward of the form $F(s,a,s')$ with this guarantee. Bonuses of another form can create loops in which the agent collects points forever, such as a cyclist who is paid for approaching the goal and not charged for leaving it, and who therefore rides in circles. The ideal potential is $V^\ast$. Two follow-up points: a potential that changes during training needs the form $\gamma\Phi_{t+1}(s')-\Phi_t(s)$, and starting the $Q$ table at $\Phi(s)$ has the same effect for a table.

**Q5 (depth). "Does TD learning converge to the same answer as Monte Carlo?"** With a table, enough visits and falling step sizes, yes, both reach $V^\pi$. With a fixed set of episodes, no. Batch Monte Carlo gives the averages of the observed returns. Batch TD gives the exact values of the Markov model estimated from the data. In Sutton and Barto's example, one episode goes from A to B with the rewards 0 and 0, six episodes from B bring 1, and one brings 0. Monte Carlo says $V(A)=0$, TD says $V(A)=V(B)=0.75$. TD is better if the state is Markov and the paths share states. With linear features, Monte Carlo goes to the best fit, while TD goes to the projected fixed point, whose error can be larger by the factor $1/\sqrt{1-\gamma^2}$ (Tsitsiklis and Van Roy, 1997).

**Q6 (math). "Show that the forward view of TD($`\lambda`$) with $`\lambda`$-returns and the backward view with eligibility traces are equivalent."** First, the forward error is a sum of TD errors, $G_t^\lambda-V(s_t)=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$. This follows from the recursion $G_t^\lambda=r_{t+1}+\gamma[(1-\lambda)V(s_{t+1})+\lambda G_{t+1}^\lambda]$. Second, the trace of a state is $e_t(s)=\sum_{k\le t}(\gamma\lambda)^{t-k}\mathbf 1[s_k=s]$. Third, exchange the sums:

```math
\sum_t\delta_te_t(s)=\sum_k\mathbf 1[s_k=s]\sum_{t\ge k}(\gamma\lambda)^{t-k}\delta_t=\sum_k\mathbf 1[s_k=s]\big(G_k^\lambda-V(s_k)\big).
```

So the total changes over an episode are equal, as long as $V$ stays fixed during the episode. If it is changed after every step, the views differ slightly, and true online TD($\lambda$) corrects this. The endpoints are TD(0) and every-visit Monte Carlo. GAE uses the same weights for advantages.

**Q7 (depth). "Your environment is partially observable. What changes?"** The observation does not determine the state. A policy that sees only the present observation can be arbitrarily bad, and the value "of an observation" depends on which hidden states usually lie behind it. The sufficient statistic is the belief $b_t(s)=P(s_t=s\mid o_{1:t},a_{1:t-1})$, updated by Bayes' rule. The problem is an MDP over beliefs, but this state space is continuous, and exact solutions are out of reach for large problems. In practice, memory replaces the belief: several stacked pictures, recurrent networks, Transformers. Two consequences are often forgotten. Bootstrapping copies the mixture of hidden states into other values, so longer returns are safer. And actions that only gather information can be optimal although they bring no reward. A good example is a robot in front of two doors that must remember a sign it saw in the corridor.

**Q8 (math). "Write the linear program for an MDP and its dual."** The primal problem minimizes $\sum_s\mu_0(s)V(s)$ under $V(s)\ge r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$ for all $s,a$, with a positive start distribution $\mu_0$. Its solution is $V^\ast$, the smallest table that satisfies all these inequalities. The dual maximizes $\sum_{s,a}d(s,a)r(s,a)$ over nonnegative $d$ with the balance

```math
\sum_ad(s',a)=(1-\gamma)\mu_0(s')+\gamma\sum_{s,a}P(s'\mid s,a)\thinspace d(s,a).
```

With the factor $1-\gamma$, $d$ is a probability distribution over states and actions, and the result is $1-\gamma$ times the value. (Without the factor, $d$ counts expected discounted visits, as in the main text.) The policy is $\pi(a\mid s)\propto d(s,a)$. The dual is useful because everything about the behaviour is linear in $d$: limits on expected costs (constrained MDPs), corrections of the state distribution in offline learning, imitation by matching visits. There are $\vert\mathcal S\vert\vert\mathcal A\vert$ inequalities, and linear programs can be solved in polynomial time. So planning in a known finite MDP is computationally easy; what is hard is a huge state space and learning the model.

**Q9 (stats). "In a gridworld, an agent at distance 4 from a goal that gives reward 1 and ends the episode follows the optimal policy with $`\gamma=0.9`$ and reward 0 elsewhere. What is the value of its state? What if each step costs $`-0.1`$ and $`\gamma=1`$?"** Say your convention first. The first reward after the present state is not discounted. The goal reward comes with the fourth step, so it is multiplied by $\gamma^3$, and $V=0.729$. In the second version three steps cost 0.1 each and the fourth brings 1, so $V=0.7$. (If the last step costs 0.1 as well, it is 0.6.) Both versions make short paths attractive, one by discounting and one by costs, but they can rank paths differently when there are rewards on the way. The interviewer wants to see whether you decide between $\gamma^3$ and $\gamma^4$ with a reason.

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

**Q10 (math). "Prove that acting greedily on a value function with max-norm error $`\varepsilon`$ loses at most $`2\gamma\varepsilon/(1-\gamma)`$, and show the bound is tight."** Greedy means $T^\pi v=T^\ast v$. Split the loss, $v^\ast-v_\pi=(T^\ast v^\ast-T^\ast v)+(T^\pi v-T^\pi v_\pi)$. The first part is at most $\gamma\varepsilon$, the second at most $\gamma(\varepsilon+\Vert v^\ast-v_\pi\Vert_\infty)$. Solve for the loss. For tightness, let one state offer "stay" for nothing or "go" to a state that pays $b$ per step forever. Raise the estimate of the first state by $\varepsilon$ and lower that of the second. If $b$ is just below $2\varepsilon$, "stay" looks better, and the agent loses $\gamma b/(1-\gamma)$. The usual follow-up is: how exact must a critic be? The loss grows linearly with the error and with the horizon. But a network controls an average error over its data and not the largest one. How far the two can be apart is measured by *concentrability coefficients*, which compare the visits of different policies (Chapter 28).

**Q11 (math). "Why does policy iteration converge in so few iterations?"** It is Newton's method for $F(v)=T^\ast v-v=0$. Where the policy $\pi$ is greedy, $F$ is linear with the derivative $\gamma P_\pi-I$, and the Newton step lands exactly on $v_\pi$. $F$ has finitely many linear pieces, so once the right piece is found, the next step is exact. In our laboratory with 300 states and $\gamma=0.99$, three rounds suffice, while value iteration is still wrong by 72 after three sweeps. Then give the other side. Each round costs a linear system. For fixed $\gamma$ the number of rounds is bounded by a polynomial (Ye, 2011; Scherrer, 2016), but exponential examples exist when $\gamma$ may approach 1.

**Q12 (depth). "Your task is continuing and you set $`\gamma=0.999`$. A colleague suggests the average-reward criterion instead. What is the difference?"** For $\gamma$ near 1, $v_\pi^\gamma=g_\pi/(1-\gamma)+h_\pi+O(1-\gamma)$. The first part is a common number, here a thousand times the mean reward. The second part tells the states apart. So with discounting the critic has to learn huge numbers whose small differences matter. The average-reward form removes the common part. Its values are of moderate size, and there is no $\gamma$ to choose. If the discount is large enough, both criteria choose policies with the same best gain (Blackwell), but nobody tells us how large "enough" is; in our laboratory the best policy changed at 0.881, for the robot at 0.388. The costs of the average-reward form: it assumes that the policy keeps returning to the same states, episodes with an end need extra care, and there are fewer finished tools. A middle way is to keep the discount and to centre the rewards.

**Q13 (math). "State a convergence theorem for linear TD and show where off-policy sampling breaks it."** Write TD as $\theta_{t+1}=\theta_t+\alpha_t(b-A\theta_t+M_{t+1})$ with $A=\Phi^\top D(I-\gamma P_\pi)\Phi$. With steps that satisfy $\sum\alpha_t=\infty$ and $\sum\alpha_t^2< \infty$, bounded iterates and noise with conditional mean zero, $\theta_t$ follows $\dot\theta=b-A\theta$ and converges to $A^{-1}b$ if all eigenvalues of $A$ have positive real parts. On-policy, $D$ belongs to the stationary distribution, and Jensen's inequality gives $\Vert P_\pi x\Vert_D\le\Vert x\Vert_D$. Hence $\theta^\top A\theta\ge(1-\gamma)\Vert\Phi\theta\Vert_D^2>0$. Off-policy the last step of Jensen's argument, the stationarity, is missing. Then $A$ may have a negative eigenvalue: $1-2\gamma$ in the two-state example, −0.2393 in Baird's. For constant steps and independent samples, the squared error is at most $(1-2\alpha\lambda)^t\Vert\theta_0-\theta_{\mathrm{TD}}\Vert^2+\alpha G^2/(2\lambda)$ with $\lambda=(1-\gamma)\omega$. Remedies: gradient TD (stable, often slow), emphatic weights (noisy), LSTD (a linear system instead of an iteration), long returns, and in deep learning target networks together with regularization.

**Q14 (math). "You roll a ten-sided die. The numbers 2 to 10 are added to your total. A 1 wipes it out. When do you stop?"** *(Reported: Jane Street, PracHub, 2025, in our wording.)* First ask what happens after a 1. *If the game is over,* the state is the total $s$, and there are two actions. Stopping pays $s$. One more roll and then stopping pays $\frac1{10}\sum_{k=2}^{10}(s+k)=\frac{9s+54}{10}$ on average. This is larger than $s$ exactly for $s< 54$. Is looking one roll ahead enough? Yes, because the total never falls while we play: once we are at 54 or more, every later total is there, too, and another roll is never worth it. So roll up to 53, stop from 55, and at 54 it makes no difference. The value of the game is 21.13. *If a 1 only resets the total and we may go on for free,* there is no best rule. Whatever limit we set, we reach it sooner or later. With the limit 100 the final total is 103 on average, with 200 it is 203. This version needs a cost per roll or a discount, and saying so is part of the answer. *Two players:* suppose the second player sees the first one's total, the higher total wins and receives its own amount. The second must beat the first or gets nothing, so a total of 54 is not safe for the first. Calculating backwards, the first player should now roll up to 77, and the game is worth 15.28 to this player. The rules in the report are short, so state which version you solve.

**Q15 (depth). "A coin has an unknown bias, uniformly distributed. You guess 100 flips, one after the other, and get 1 euro per right guess. What is the best strategy, and what would you pay?"** *(Reported: Jane Street, PracHub, 2025, in our wording.)* This is a belief-state problem. The hidden state is the bias $p$. After $h$ heads and $t$ tails, the belief is a Beta distribution with the mean $\frac{h+1}{h+t+2}$, so the pair $(h,t)$ is a sufficient state. Our guess does not influence what we see, so there is no reason to sacrifice a guess for information. The greedy rule is optimal: guess the side seen more often. The value follows from $V(h,t)=\max(\hat p,1-\hat p)+\hat pV(h+1,t)+(1-\hat p)V(h,t+1)$ with $\hat p$ the mean, and gives 73.78 euros. A check: with a known bias we would win $100\cdot\mathbb E\max(p,1-p)=75$. So not knowing the coin costs only 1.22 euros. If we saw the coin only when we guessed heads, information would have a price, and greedy would no longer be optimal. That is a bandit problem.

```python
# Two interview games solved as decision processes.
import numpy as np
from functools import lru_cache

# Ten-sided die: 2..10 are added to the total, a 1 destroys it and ends the game.
roll = np.arange(2, 11)
value = np.arange(200, dtype=float)              # stopping pays the total s
for s in range(60, -1, -1):
    go_on = value[s + roll].sum() / 10
    value[s] = max(s, go_on)
keep = [s for s in range(60) if value[s] > s + 1e-12]
print("die game: value %.3f, roll while the total is at most %d; indifferent at %s"
      % (value[0], max(keep), [s for s in range(60) if (9 * s + 54) / 10 == s]))

# Two players, one after the other; the second one sees the first total.
def second_wins(total):
    """Chance that the second player ends above the first total."""
    limit = max(total, 53)           # once ahead, she plays the single game
    chance = np.zeros(limit + 12)
    chance[limit + 1:] = 1.0
    for s in range(limit, -1, -1):
        chance[s] = chance[s + roll].sum() / 10
    return chance[0]
stop = np.array([s * (1 - second_wins(s)) for s in range(200)])
first = stop.copy()
for s in range(150, -1, -1):
    first[s] = max(stop[s], first[s + roll].sum() / 10)
assert all(first[s] > stop[s] for s in range(78))
print("two players: the first rolls while the total is at most %d, value %.3f"
      % (max(s for s in range(150) if first[s] > stop[s] + 1e-12), first[0]))

# If a 1 only resets the total and the player may go on, thresholds are unlimited.
def reset_game(threshold):
    """Expected final total when we roll until reaching the threshold."""
    keep_part, reset_part = np.zeros(threshold + 11), np.zeros(threshold + 11)
    keep_part[threshold:] = np.arange(threshold, threshold + 11)
    for s in range(threshold - 1, -1, -1):       # W(s) = keep + reset * W(0)
        keep_part[s] = keep_part[s + roll].sum() / 10
        reset_part[s] = 0.1 + reset_part[s + roll].sum() / 10
    return keep_part[0] / (1 - reset_part[0])
print("reset game, stop at 50, 100, 200:",
      [round(reset_game(t), 1) for t in (50, 100, 200)])

# Coin with unknown bias (uniform prior), 100 guesses, one euro per right guess.
@lru_cache(None)
def coin(heads, tails, left):
    if left == 0:
        return 0.0
    p = (heads + 1) / (heads + tails + 2)        # posterior mean: the belief state
    return (max(p, 1 - p) + p * coin(heads + 1, tails, left - 1)
            + (1 - p) * coin(heads, tails + 1, left - 1))
print("coin game, 100 flips: %.3f; if the bias were known: 75" % coin(0, 0, 100))
```

**Q16 (math). "By which factor does the $`n`$-step operator contract, and by which factor the operator of the $`\lambda`$-return?"** The mean $n$-step target is $(T^\pi)^nV$, so the factor is $\gamma^n$. The mean $\lambda$-return is the average of these with the weights $(1-\lambda)\lambda^{n-1}$. The triangle inequality gives

```math
(1-\lambda)\sum_{n\ge1}\lambda^{n-1}\gamma^n=\frac{\gamma(1-\lambda)}{1-\gamma\lambda}.
```

For $\gamma=0.99$ and $\lambda=0.95$ this is $0.0495/0.0595=0.832$. A single $n$-step return has the same factor for $n=\ln0.832/\ln0.99\approx18$. So $\lambda=0.95$ pulls as strongly as 18 steps. It is wrong to conclude that it is as noisy as 18 steps: Daley, White and Machado (2024) prove that such averages have a lower variance than the single $n$-step return with the same factor. The factor concerns the mean update only; the noise is a separate matter.

**Q17 (debugging). "The explained variance of your critic is 0.95, but the policy does not improve. What do you check?"** The number compares the critic with its own targets. If the targets are bootstrapped, both can share an error. So first compare with fresh returns that do not use the critic, and look at the mean difference as well. Second, much of the variance may come from something easy, such as the time that is left. Then the critic is good at telling early from late but blind to what matters, the difference between actions in similar states. Compare the advantages with a Monte Carlo test: from one state, try two actions many times. Third, check the way from the advantage to the policy: the sign, the normalization, a wrong mask, or the actions stored after clipping and not before.

**Q18 (math). "Which changes of the traces alter the solution of off-policy TD, and which do not?"** Look at the mean update at the true values. For the correct ratio, $\mathbb E_\mu[\rho\delta\mid s]=\mathbb E_\pi[\delta\mid s]=0$. A trace multiplies this by coefficients that depend on earlier steps. Zero times anything is zero, so $V^\pi$ remains a solution. Retrace changes only such coefficients. If the ratio of $\delta$ itself is cut to $\min(\bar\rho,\rho)$, the equation becomes $\sum_a\min(\bar\rho\mu,\pi)\thinspace\mathbb E[\delta\mid s,a]=0$. This is the Bellman equation of the policy proportional to $\min(\bar\rho\mu,\pi)$, so V-trace evaluates this policy. *By hand:* let $\mu=(0.9,0.1)$, $\pi=(0.1,0.9)$ and $\bar\rho=1$. The minimum is $(0.1,0.1)$, so V-trace evaluates the policy $(0.5,0.5)$.

**Q19 (design). "Design the reward for an automated car that must respect the speed limit."** *(Listed on PracHub, 2026, without a company, in our wording.)* Begin with what is wanted: arrive, keep the limit, drive smoothly. A pure penalty for speeding has the optimum of standing still. A reward for progress plus a fixed penalty has a price: if the penalty is small, speeding is worth it. A limit that must hold is a constraint and not a price. So either limit the actions directly, or write a constrained MDP: maximize progress under a bound on the expected violations, and adapt the multiplier of the penalty until the bound holds. A bound on the *expected* violations still allows a few large ones, so add a hard limit in the controller. Use a penalty that grows with the excess instead of a jump, since a jump gives no direction. Hints such as "slow down before the sign" should be potential-based. The upcoming limit must be in the state, otherwise the car cannot brake in time. Then test for tricks: driving just below the threshold of the sensor, or standing still.

**Q20 (depth). "Your robot is controlled 10 times per second. You change it to 100 times per second, and learning fails. Why?"** With $\gamma$ unchanged, the horizon in seconds is ten times shorter. Use $\gamma^{1/10}$. If the reward is paid per step, a second is now worth ten times as much; multiply by the length of a step. The advantage of a single action becomes small, because one hundredth of a second changes little, while the noise of the returns stays the same. So the signal of the policy gradient disappears in the noise. The $n$-step return and the length of the rollout cover ten times less time; adapt $n$, and $\lambda$ to about $\lambda^{1/10}$. Independent exploration noise at each step averages out over the ten steps, so the robot trembles and goes nowhere; use correlated noise or hold an action for several steps. In the limit of ever smaller steps, $Q(s,a)$ tends to $V(s)$ for all actions, so methods that compare $Q$ values fail first.

## Exercises

The first nine exercises repeat main results. The others go from easy to hard, and most of them can be answered in an interview in a few minutes. "The robot" is always the battery robot with $\gamma=0.8$, if nothing else is said.

**Exercise 27.1.** A two-state continuing MDP: from state A, reward 1 and move to B; from B, reward 0 and move to A. With $\gamma=0.9$, compute $V(A)$ and $V(B)$.

*Solution.* $V(A)=1+0.9V(B)$ and $V(B)=0.9V(A)$. Insert the second into the first: $V(A)=1+0.81V(A)$, so $V(A)=1/0.19=5.26$ and $V(B)=4.74$.

**Exercise 27.2.** Prove that adding a constant $c$ to all rewards does not change the optimal policy of a continuing MDP, and give an episodic counterexample.

*Solution.* Every return grows by $c\sum_k\gamma^k=c/(1-\gamma)$, whatever the policy does. So all comparisons stay the same. In a task with an end, a policy that lasts $T$ steps gains only $c(1-\gamma^T)/(1-\gamma)$. Take a state with two actions: "finish" pays 1 and ends, "wait" pays 0 and stays. Without a constant, finishing at once is best. With $c=1$ and $\gamma=0.9$, finishing is worth 2, while waiting forever is worth 10.

**Exercise 27.3.** Show that the $n$-step TD advantage equals the sum of discounted one-step TD errors.

*Solution.* Write out $\sum_{l=0}^{n-1}\gamma^l\big(r_{t+l+1}+\gamma V(s_{t+l+1})-V(s_{t+l})\big)$. The term $\gamma^{l+1}V(s_{t+l+1})$ of one summand cancels $-\gamma^{l+1}V(s_{t+l+1})$ of the next. The rewards, $\gamma^nV(s_{t+n})$ and $-V(s_t)$ are left. This is the $n$-step return minus $V(s_t)$.

**Exercise 27.4.** With $\gamma=0.99$, how many value-iteration sweeps guarantee a max-norm error below $10^{-3}$ times the initial error?

*Solution.* We need $0.99^k\le10^{-3}$, so $k\ge\ln(10^{-3})/\ln0.99=687.3$, hence 688 sweeps.

**Exercise 27.5.** An on-policy stream visits state A three quarters of the time and state B one quarter of the time. The expected return is 0 at A and 4 at B. Your regressor can predict only one constant $c$ for both states. What does every-visit Monte Carlo regression learn with enough representative data?

*Solution.* Let $G$ be the random return. In each state the mean squared error is $\mathrm{Var}(G\mid s)+(V^\pi(s)-c)^2$. The variance does not depend on $c$. So we minimize $\frac34c^2+\frac14(4-c)^2$. The derivative is $\frac32c+\frac12(c-4)=2c-2$, and it is zero at $c=1$. This is the mean of the values, weighted with the visits. Neither state is predicted correctly, because the function cannot express two different values.

**Exercise 27.6.** Show that one step of policy iteration from $v_k$ equals a Newton step on $F(v)=T^\ast v-v$.

*Solution.* Let $\pi$ be greedy for $v_k$. Near $v_k$, $F(v)=r_\pi+(\gamma P_\pi-I)v$, with the derivative $J=\gamma P_\pi-I$. The Newton step is $v_k-J^{-1}(r_\pi+Jv_k)=-J^{-1}r_\pi=(I-\gamma P_\pi)^{-1}r_\pi=v_\pi$.

**Exercise 27.7.** A two-state chain alternates deterministically between states with rewards 1 and 0. Compute its gain and bias (normalized so that $d^\top h=0$) and check the Laurent expansion against Exercise 27.1.

*Solution.* Both states are visited half of the time, so $g=\frac12$. The Poisson equation in the first state is $h_1=1-\frac12+h_2$, so $h_1-h_2=\frac12$. With $h_1+h_2=0$ we get $h=(\frac14,-\frac14)$. For $\gamma=0.9$ the expansion gives $5\pm0.25$, so 5.25 and 4.75. The exact values are 5.26 and 4.74. (The chain has the period 2, so $P^t$ has no limit. The expansion still holds, with averages in place of the limit.)

**Exercise 27.8.** Derive $\mathrm{MSPBE}(\theta)=(b-A\theta)^\top C^{-1}(b-A\theta)$.

*Solution.* The projection is $\Pi_D=\Phi C^{-1}\Phi^\top D$, and it leaves $\Phi\theta$ unchanged. So the difference of both sides is $\Pi_D(T^\pi\Phi\theta-\Phi\theta)=\Phi C^{-1}(b-A\theta)$. Its squared $D$-norm is $(b-A\theta)^\top C^{-1}(\Phi^\top D\Phi)C^{-1}(b-A\theta)$, and the bracket in the middle is $C$, which cancels one inverse.

**Exercise 27.9.** For linear TD with a constant step under independent sampling, how does the stationary error scale with $\alpha$ and with $1-\gamma$ according to the bound, and what does the laboratory measure?

*Solution.* The permanent part of the bound is $\alpha G^2/(2(1-\gamma)\omega)$. It is proportional to $\alpha$ and to $1/(1-\gamma)$. The laboratory varies only $\alpha$. The measured error divided by $\alpha$ stays between 1.28 and 1.54 while $\alpha$ changes by a factor of 8, which fits. The errors are 30 to 50 times smaller than the bound, because the bound uses the worst direction, with the strength 0.0392, while the real strength is at least 0.393. How the error depends on $\gamma$ was not measured.

### More practice, from easy to hard

**Exercise 27.10.** An episode brings the rewards $2,0,5$ and ends. Calculate all returns for $\gamma=0.9$.

*Solution.* Backwards: $G_2=5$, $G_1=0+4.5=4.5$, $G_0=2+4.05=6.05$.

**Exercise 27.11.** Which of these are Markov states? (a) The position of a car, if the action is the acceleration. (b) The board of a chess game, including who moves next and the castling rights. (c) The last word of a text, for predicting the next word.

*Solution.* (a) No. The next position also depends on the speed. (b) Almost. The rule about repeated positions needs the history of positions, so strictly it must be added. (c) No. The next word depends on earlier words, too.

**Exercise 27.12.** The careful robot has $V_F=25$ and $V_L=20$. Calculate all four advantages.

*Solution.* $Q(F,\text{deliver})=7+0.4\cdot25+0.4\cdot20=25$ and $Q(F,\text{charge})=20$. $Q(L,\text{deliver})=3+0.4\cdot20=11$ and $Q(L,\text{charge})=20$. The advantages are $0,-5,-9,0$. None is positive, so the policy is optimal.

**Exercise 27.13.** A robot chooses between both actions with probability $1/2$ in each state. Calculate its values.

*Solution.* $V_F=\frac12(7+0.4V_F+0.4V_L)+\frac12\cdot0.8V_F$, so $0.4V_F=3.5+0.2V_L$. $V_L=\frac12(3+0.4V_L)+\frac12\cdot0.8V_F$, so $0.8V_L=1.5+0.4V_F$. Insert the first into the second: $0.6V_L=5$. So $V_L=8.33$ and $V_F=12.92$.

**Exercise 27.14.** A program for policy evaluation stops when no entry changes by more than 0.01. How large can the error still be for $\gamma=0.9$ and for $\gamma=0.999$?

*Solution.* The bound is $\gamma\epsilon/(1-\gamma)$: 0.09 for the first and 9.99 for the second. With large discounts, choose the tolerance as $\epsilon=(1-\gamma)\eta/\gamma$ for the desired accuracy $\eta$.

**Exercise 27.15.** The table is $V(F)=10$, $V(L)=4$. A step goes from low to full with the reward 0. Calculate the TD error and the new entry for $\alpha=0.5$.

*Solution.* $\delta=0+0.8\cdot10-4=4$, so $V(L)=4+2=6$.

**Exercise 27.16.** A recorded piece has the TD errors $1,-2,3$ and is then truncated. With $\gamma=1$ and $\lambda=0.5$, calculate the advantages.

*Solution.* Backwards: 3, then $-2+0.5\cdot3=-0.5$, then $1+0.5\cdot(-0.5)=0.75$. The truncation changes nothing in this calculation. It was already used in the last TD error, which contains the value of the last state.

**Exercise 27.17.** Why does the value of the state in which an episode terminates never appear in the updates, while the value of the state at a truncation does?

*Solution.* After a true end no reward can follow, so its value is zero by definition. After a truncation the task would continue, and the expected future reward is the ordinary value of that state.

**Exercise 27.18.** A reward of 1 comes only at the end of a corridor of 50 places, $\gamma=1$. How many episodes does TD(0) need, at least, before the first place gets a positive value, if all values start at zero? How many does TD($\lambda$) with $\lambda>0$ need?

*Solution.* TD(0) moves the news back by one place per episode, if the updates are made in the order of time. The last place learns it in episode 1, the first in episode 50. With traces, all places get a part of the first surprise in episode 1. The first place gets the weight $\lambda^{49}$, which is 0.08 for $\lambda=0.95$ and practically zero for $\lambda=0.5$.

**Exercise 27.19.** In the corridor of Exercise 27.18, you keep the recorded episode and update backwards from the end with $\alpha=1$. How many passes do you need?

*Solution.* One. Each place then copies the value that its successor has just received. This is the reason why replaying an episode in reverse order, or prioritized sweeping, is so effective.

**Exercise 27.20.** Two estimates of $V=10$ are available: a Monte Carlo target with standard deviation 6 and no bias, and a one-step target with standard deviation 2 and bias −1.5. Which has the smaller mean squared error for one sample, and which for an average of 25 independent samples?

*Solution.* One sample: 36 against $4+2.25=6.25$, so the one-step target wins. Average of 25: $36/25=1.44$ against $4/25+2.25=2.41$, so Monte Carlo wins. Averaging removes noise but not bias.

**Exercise 27.21.** A behaviour policy chooses between two actions with probability $1/2$ each. The target policy chooses the first with probability 0.9. What are the mean and the variance of the importance ratio, and what is the variance of the product of 10 independent ratios?

*Solution.* The ratio is 1.8 or 0.2. The mean is $0.5\cdot1.8+0.5\cdot0.2=1$. The mean square is $0.5\cdot3.24+0.5\cdot0.04=1.64$, so the variance is 0.64. For the product, the mean squares multiply: $1.64^{10}=140.7$, and the variance is 139.7.

**Exercise 27.22.** The model of a robot is wrong with total variation $\tau=0.02$ per step. The reward lies between 0 and 1, and $\gamma=0.95$. Compare both bounds for the error of the values with the largest possible value.

*Solution.* The first bound with $\epsilon=0.04$ is $0.95\cdot0.04/0.0025=15.2$. The second is $\frac{0.95\cdot0.02}{0.05\cdot(1-0.95\cdot0.98)}=\frac{0.019}{0.05\cdot0.069}=5.5$. The largest possible value is $1/0.05=20$. The first bound is nearly empty, the second still says something.

**Exercise 27.23.** Use the performance-difference lemma to calculate how much the bold robot loses against the careful one when both start with a low battery.

*Solution.* The careful robot starts at low. Its discounted visits satisfy $n_L=1+0.4n_F$ and $n_F=0.8n_L+0.4n_F$, so $n_F=\frac43n_L$ and $n_L=1/(1-0.5333)=2.143$. With the advantage 7 at low battery, the gain is 15. Indeed $20-5=15$.

**Exercise 27.24.** The robot gets the potential $\Phi(F)=\Phi(L)=10$ and, by mistake, also $\Phi(\text{end})=10$. What happens to the values of the bold robot, and what would be right?

*Solution.* The added term is $0.8\cdot10-10=-2$ at every step, also at the last one. With the correct $\Phi(\text{end})=0$ the last step adds −10. The correct shaped values are $15-10=5$ and $5-10=-5$. With the mistake, $V_L=3-2+0.4V_L$ gives 1.67 in place of −5, and $V_F=5+0.4V_F+0.4\cdot1.67$ gives 9.44 in place of 5. The mistake makes the end look better than it is by $\gamma\Phi(\text{end})$ at each ending.

**Exercise 27.25.** With two days left and without discount, the robot has a low battery. What should it do with one, two and three days left?

*Solution.* One day: deliver, 3 against 0. The best values with one day left are $(7,3)$. Two days: charging gives $0+7=7$, delivering $3+1.5=4.5$, so charge. At full battery, $7+3.5+1.5=12$. So the values are $(12,7)$. Three days: charging gives 12, delivering $3+3.5=6.5$, so charge. Only on the last day it gambles.

**Exercise 27.26.** Show that for a policy with stationary distribution $d$, the mean of the discounted values is $d^\top v_\pi=g_\pi/(1-\gamma)$ exactly. What does this say about comparing policies by "the average discounted value over the states they visit"?

*Solution.* Multiply $v=r+\gamma Pv$ by $d^\top$ from the left: $d^\top v=g_\pi+\gamma d^\top Pv=g_\pi+\gamma d^\top v$, because $d^\top P=d^\top$. Solve for $d^\top v$. So this measure is the average reward in disguise, for every $\gamma$, and the discount has no influence on the ranking. For the careful robot, $\frac23\cdot25+\frac13\cdot20=23.33=4.667/0.2$.

**Exercise 27.27.** A critic predicts values that are too high by 5 in all states, with $\gamma=0.98$. What is the mean TD error? What does it teach you?

*Solution.* $-(1-\gamma)\cdot5=-0.1$. A constant error is almost invisible in the TD errors. Compare with real returns.

**Exercise 27.28.** Why can one not estimate the squared Bellman error from ordinary recorded transitions, and what is estimated instead?

*Solution.* The mean of the squared TD error is the squared Bellman error plus the variance of the target. The two parts cannot be separated with a single next state per state. A critic with a smaller mean squared TD error may therefore be worse. With two independent next states, the product of the two TD errors is unbiased for the square of the mean.

**Exercise 27.29.** With the features $\phi(F)=2$, $\phi(L)=1$ and data only from full batteries, does TD for the careful robot converge? And with data only from low batteries?

*Solution.* Only full: $A=2(2-0.8\cdot1.5)=1.6>0$, so yes. It goes to $\theta=14/1.6=8.75$. Only low: $A=1\cdot(1-0.8\cdot2)=-0.6< 0$, so $\theta$ grows without limit. This is the two-state divergence inside our own example.

**Exercise 27.30.** In the previous exercise, let a share $q$ of the data come from low batteries. For which $q$ does TD converge?

*Solution.* $A=1.6(1-q)-0.6q=1.6-2.2q>0$ for $q< 0.727$. On-policy $q=\frac13$. So a moderate mismatch does no harm; stability is lost only beyond a limit.

**Exercise 27.31.** A target network is replaced after every $K$ steps. For the two-state example with step size $\alpha$ and without a penalty, derive the growth factor per period.

*Solution.* With the frozen target $u=2\gamma\bar\theta$, the inner steps are $\theta\leftarrow\theta+\alpha(u-\theta)$. The distance to $u$ shrinks by $1-\alpha$ per step. After $K$ steps, $\theta=u+(1-\alpha)^K(\bar\theta-u)$. So the factor is $2\gamma-(2\gamma-1)(1-\alpha)^K$. For $K=1$ this is $1+\alpha(2\gamma-1)$, for large $K$ it is $2\gamma$. With $\gamma=0.9$, $\alpha=0.05$ and $K=10$ it is $1.8-0.8\cdot0.599=1.321$, as in the table.

**Exercise 27.32.** Prove that $T^\ast$ satisfies $T^\ast(v+c\mathbf 1)=T^\ast v+\gamma c\mathbf 1$ for a constant $c$. Use it to show that if $T^\ast v\le v+\epsilon\mathbf 1$, then $V^\ast\le v+\frac{\epsilon}{1-\gamma}\mathbf 1$.

*Solution.* Each action value contains $\gamma\sum_{s'}P(s'\mid s,a)(v(s')+c)$, so it grows by $\gamma c$, and so does the maximum. Now apply $T^\ast$ to the assumption: $(T^\ast)^2v\le T^\ast v+\gamma\epsilon\mathbf 1\le v+(\epsilon+\gamma\epsilon)\mathbf 1$. Going on, $(T^\ast)^kv\le v+\epsilon(1+\gamma+\cdots+\gamma^{k-1})\mathbf 1$. Let $k$ grow.

**Exercise 27.33.** For a finite horizon $H$ without discount, every one-step error of the values is at most $\varepsilon$. That is, $\vert\hat V_h-T\hat V_{h+1}\vert\le\varepsilon$ for all $h$, with $\hat V_H=0$. How large can the error at the start be?

*Solution.* The operator without discount does not enlarge the largest difference. So the error at step $h$ is at most $\varepsilon$ plus the error at step $h+1$. Adding up, it is at most $H\varepsilon$. The horizon $H$ takes the place of $1/(1-\gamma)$.

**Exercise 27.34.** Show that the return of the robot has the variance recursion $\sigma^2(s)=\mathrm{Var}(r+\gamma V^\pi(s'))+\gamma^2\mathbb E[\sigma^2(s')]$, and calculate the standard deviation for the careful robot.

*Solution.* Condition on the first step. The conditional mean of the return is $r+\gamma V^\pi(s')$, the conditional variance is $\gamma^2\sigma^2(s')$. The law of total variance adds the variance of the first and the mean of the second. Careful robot: at low battery nothing is random in the first step, so $\sigma_L^2=0.64\sigma_F^2$. At full battery, $7+0.8\cdot25=27$ or $7+0.8\cdot20=23$, with variance 4. So $\sigma_F^2=4+0.32\sigma_F^2+0.32\cdot0.64\sigma_F^2$, which gives $\sigma_F^2=4/0.4752=8.42$. The standard deviations are 2.90 and 2.32, much smaller than the 7 of the bold robot.

**Exercise 27.35.** You may collect data of the robot with a behaviour policy of your choice and want to know the value of the careful policy at full battery. Is the careful policy itself the best choice for collecting data?

*Solution.* It is the natural choice, and without knowledge a good one, since all ratios are 1. But it need not be the best. The only randomness is what happens at full battery. There the choice of the actions is clear, so nothing is gained by other actions in this example. In general, a behaviour policy that visits states with uncertain outcomes more often, together with importance weights, can have a lower variance. This is importance sampling used on purpose. With a wrong guess about where the uncertainty lies, the variance becomes larger.

**Exercise 27.36.** *(Implementation.)* Write a test that finds each of the four wrong programs of the section "Common errors". Which data do you need?

*Solution.* Test the target function alone, with arrays of three steps and hand-made values, for example rewards $(1,2,3)$, next values $(10,20,30)$ and $\gamma=0.5$. Mark step 2 as truncated and step 3 as terminated. The one-step targets must be $1+5=6$, $2+10=12$ and 3. A time limit treated as an end gives 2 at step 2. A missing mask gives 18 at step 3. For the reset error, let the environment return a special number, such as 1,000, as the first observation of each episode, and check that it never appears as a next state. For the shift, use rewards that contain the number of their step. No training is needed for any of these tests.

### Check the hand calculations

The next program repeats the calculations of the text and of the exercises.

```python
# The small hand calculations of this chapter.
from math import log, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

def solve(p, r, g=0.8):
    p = np.array(p, float)
    return np.linalg.solve(np.eye(len(p)) - g * p, np.array(r, float))

bold, careful = [[0.5, 0.5], [0, 0.5]], [[0.5, 0.5], [1, 0]]
assert near(solve(bold, [7, 3]), [15, 5]) and near(solve(careful, [7, 0]), [25, 20])
# The discount at which the plan changes.
g0 = (8.5 - sqrt(8.5**2 - 24)) / 4
v = solve(careful, [7, 0], g0)
assert near(g0, 0.388) and near(v[1], 3 + 0.5 * g0 * v[1])
# Shaping, constants, variance of the return.
assert near(solve(careful, [4.6, 3.2]), [21, 20])
assert near([36 / 0.68, (16 + 0.32 * 36 / 0.68) / 0.68], [52.9, 48.4])
assert near(48.44 / 0.01, 4840)
# Targets of the recorded episode.
assert near([7 + 0.8 * 6.2, 7 + 3.2, 7 + 5.6 + 0.64 * 4], [11.96, 10.2, 15.16])
assert near([0.5 * 10.2 + 0.25 * (15.16 + 11.96), 0.2 + 0.4 * 6.2 - 0.16 * 5],
            [11.88, 1.88])
assert near(6.2 - 5 * 1.4, 4.2 - 5) and near([4 + 0.1 * 6.2], [4.62])
# Two-state evaluation and sweeps.
assert near(solve([[0.9, 0.1], [0.2, 0.8]], [1, 0], 0.9), [7.57, 4.86])
assert np.ceil(log(7600) / log(1 / 0.9)) == 85
# Visits, simulation lemma, constrained program.
visits = np.linalg.solve(np.eye(2) - 0.8 * np.array(careful).T, [1, 0])
assert near(visits, [3.571, 1.429]) and near(visits[1] * 7, 10)
def coupling(tau, g, rmax=1):
    return g * tau * rmax / ((1 - g) * (1 - g * (1 - tau)))
assert near([7 / 0.264, coupling(0.1, 0.8, 7), coupling(0.01, 0.99)], [26.5, 10, 49.7])
assert near([7 * 3 + 3 / 3, 1 / (1 + 1 / 3)], [22, 0.75])
# Linear TD with one feature.
d, f, val = np.array([2, 1]) / 3, np.array([2.0, 1]), np.array([25.0, 20])
A = 2 / 3 * 2 * (2 - 0.8 * 1.5) + 1 / 3 * (1 - 1.6)
td, fit = 28 / 3 / A, (d * f * val).sum() / (d * f * f).sum()
size = [sqrt((d * (val - f * t) ** 2).sum()) for t in (td, fit)]
assert near([A, td, fit, *size], [0.8667, 10.77, 13.33, 6.03, 4.08])
assert near([1 / sqrt(1 - g * g) for g in (0.8, 0.9, 0.99)], [1.67, 2.29, 7.09])
assert near(42 / 3.4, 12.4) and near([1.08**100], [2200])
# Debugging question, average reward, expansion.
assert near(log(1 - 5 / 30) / log(0.99), 18.1)
gain, h = 14 / 3, np.array([14 / 9, -28 / 9])
assert near(h[0] - h[1], gain) and near(gain / 0.2 + h, [24.9, 20.2])
# Belief updates and the QMDP threshold.
assert near([0.4 / 0.45, 0.1 / 0.55, 5 / 14], [0.889, 0.182, 0.357])
# Exact critic on the line, effect of the wrong discount.
B = -1 / (1 - 0.81 * 0.95)
top = (1 + 0.09 * 0.95 * B) / 0.05
assert near([top, top + B / 4, top + B], [12.58, 11.50, 8.24])
assert near(solve(careful, [7, 0], 0.99) @ [1, -1], 4.68)
# Exercises.
assert near(solve([[0, 1], [1, 0]], [1, 0], 0.9), [5.26, 4.74])
assert near([1 / 0.1, 1 + 1], [10, 2]) and np.ceil(log(1e-3) / log(0.99)) == 688
assert near(solve([[0.75, 0.25], [0.5, 0.25]], [3.5, 1.5]), [12.92, 8.33])
assert near([0.95**49, 1.64**10], [0.081, 140.7])
assert near([0.95 * 0.04 / 0.0025, coupling(0.02, 0.95)], [15.2, 5.5])
visits = np.linalg.solve(np.eye(2) - 0.8 * np.array(careful).T, [0, 1])
assert near([visits[1], 7 * visits[1]], [2.143, 15])
low = 1 / 0.6
assert near([low, (5 + 0.4 * low) / 0.6], [1.67, 9.44])
assert near([14 / 1.6, 1.6 / 2.2, 1.8 - 0.8 * 0.95**10], [8.75, 0.727, 1.321])
var = 4 / (1 - 0.32 - 0.32 * 0.64)
assert near([var, sqrt(var), 0.8 * sqrt(var)], [8.42, 2.90, 2.32])
assert near([0.0495 / 0.0595, log(0.832) / log(0.99)], [0.832, 18.3])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Bellman targets

**Fundamentals.** A move gives reward 2 and reaches a state with value 6. With discount $\gamma=1/2$, compute its one-step target.

**Follow-up.** A deterministic one-state process returns to itself forever and earns reward 2 per step. Derive its value for $0\le\gamma<1$ and compare it to a three-reward truncation at $\gamma=1/2$.

### Worked solutions

**Fundamentals.** The target is the reward plus the discounted value of the next state, $2+\frac12\cdot6=5$. If the move had ended the task, it would be only 2.

**Follow-up.** After one step the process is in the same situation as before, so the future is worth $V$ again. Hence $V=2+\gamma V$ and $V=2/(1-\gamma)$. For $\gamma=\frac12$ this is 4. Three rewards give $2+1+\frac12=3.5$. What is missing is the value after three steps, discounted three times: $(\frac12)^3\cdot4=0.5$. This is exactly the term that bootstrapping adds at a truncation.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

**Books and notes.** Sutton and Barto, *Reinforcement Learning: An Introduction* (2nd ed., freely available from the authors), chapters 3 to 7 and 12, is the standard source. The CS229 notes on reinforcement learning ([S13](source:S13)) give a compact derivation of MDPs and value iteration. The MIT 6.231 slides on dynamic programming ([B18](source:B18)) treat Bellman operators rigorously. Murphy's *Reinforcement Learning: An Overview* ([B08](source:B08)) and *Algorithms for Decision Making* ([B07](source:B07)) cover the material with modern notation and pseudocode. Agarwal, Jiang, Kakade and Sun, *Reinforcement Learning: Theory and Algorithms*, covers sample complexity. Puterman, *Markov Decision Processes* (1994), chapters 5–8 and 10, treats average reward and Blackwell optimality. Bertsekas and Tsitsiklis, *Neuro-Dynamic Programming* (1996), treats stochastic approximation.

*Revised in December 2026.* What was read for this edition, and how far. For every arXiv link below the abstract was read and compared with the sentences of this chapter; the full papers were not read. None of their experiments was repeated. Many works of 2026 are preprints without review.

**Estimating values.** Schulman et al., ["High-dimensional continuous control using generalized advantage estimation"](https://arxiv.org/abs/1506.02438) (2016); Pardo et al., ["Time limits in reinforcement learning"](https://arxiv.org/abs/1712.00378) (2018); van Seijen et al., ["True online temporal-difference learning"](https://arxiv.org/abs/1512.04087) (2016); Cheikhi and Russo, ["On the statistical benefits of temporal difference learning"](https://arxiv.org/abs/2301.13289) (2023); Amiranashvili et al., ["TD or not TD"](https://arxiv.org/abs/1806.01175) (2018); Bortkiewicz et al., ["Is temporal difference learning the gold standard for stitching in RL?"](https://arxiv.org/abs/2510.21995) (2025); Daley, White and Machado, ["Averaging n-step returns reduces variance in reinforcement learning"](https://arxiv.org/abs/2402.03903) (2024); Daley, Machado and White, ["Demystifying the recency heuristic in temporal-difference learning"](https://arxiv.org/abs/2406.12284) (2024); Pan and Schölkopf, ["On the variance of temporal difference learning and its reduction using control variates"](https://arxiv.org/abs/2606.20357) (2026).

**Off-policy estimates.** Jiang and Li, ["Doubly robust off-policy value evaluation for reinforcement learning"](https://arxiv.org/abs/1511.03722) (2016); Munos et al., ["Safe and efficient off-policy reinforcement learning"](https://arxiv.org/abs/1606.02647) (Retrace, 2016); Espeholt et al., ["IMPALA"](https://arxiv.org/abs/1802.01561) (V-trace, 2018). The abstracts do not describe the cuts of the ratios. The argument about the fixed points is derived in the text. Thomas and Brunskill, ["Data-efficient off-policy policy evaluation"](https://arxiv.org/abs/1604.00923) (2016), is a further source.

**Planning and complexity.** Hansen, Miltersen and Zwick, ["Strategy iteration is strongly polynomial"](https://arxiv.org/abs/1008.0530) (2013), whose abstract also states Ye's bound; Scherrer, ["Improved and generalized upper bounds on the complexity of policy iteration"](https://arxiv.org/abs/1306.0386) (2016); Fearnley, ["Exponential lower bounds for policy iteration"](https://arxiv.org/abs/1003.3418) (2010); Feinberg and Huang, ["The value iteration algorithm is not strongly polynomial"](https://arxiv.org/abs/1312.6832) (2014); Zhong and Ye, ["Policy iteration is not polynomial for deterministic Markov decision processes"](https://arxiv.org/abs/2609.40147) (2026); Qiao et al., ["Strongly polynomial multi-switch policy iteration"](https://arxiv.org/abs/2612.19503) (2026); Lee, ["Beyond the Bellman fixed point"](https://arxiv.org/abs/2604.17457) (2026); Lobel and Parr, ["An optimal tightness bound for the simulation lemma"](https://arxiv.org/abs/2406.16249) (2024). Samples: Azar, Munos and Kappen, ["On the sample complexity of reinforcement learning with a generative model"](https://arxiv.org/abs/1206.6461) (2012, journal version 2013); Agarwal, Kakade and Yang, ["Model-based reinforcement learning with a generative model is minimax optimal"](https://arxiv.org/abs/1906.03804) (2020); Li, Cai, Chen et al., ["Is Q-learning minimax optimal?"](https://arxiv.org/abs/2102.06548) (2021, journal version 2024); Zurek and Chen, ["Bellman residual bracketing"](https://arxiv.org/abs/2611.19566) (2026).

**Convergence.** Bhandari, Russo and Singal, ["A finite time analysis of temporal difference learning with linear function approximation"](https://arxiv.org/abs/1806.02450) (2018); Srikant and Ying, ["Finite-time error bounds for linear stochastic approximation and TD learning"](https://arxiv.org/abs/1902.00923) (2019); Sutton, Mahmood and White, ["An emphatic approach to the problem of off-policy temporal-difference learning"](https://arxiv.org/abs/1503.04269) (2016); Qian and Zhang, ["Revisiting a design choice in gradient temporal difference learning"](https://arxiv.org/abs/2308.01170) (2025); Jin, White and Wang, ["On convergence of gradient temporal-difference learning with regularized corrections and eligibility traces"](https://arxiv.org/abs/2611.05869) (2026); Lim and Lee, ["Analysis of multi-step off-policy methods with linear function approximation"](https://arxiv.org/abs/2502.08941) (2025); Zhang, Yao and Whiteson, ["Breaking the deadly triad with a target network"](https://arxiv.org/abs/2101.08862) (2021); Fellows, Smith and Whiteson, ["Why target networks stabilise temporal difference methods"](https://arxiv.org/abs/2302.12537) (2023); Gallici et al., ["Simplifying deep temporal difference learning"](https://arxiv.org/abs/2407.04811) (2024); van Hasselt et al., ["Deep reinforcement learning and the deadly triad"](https://arxiv.org/abs/1812.02648) (2018).

**Average reward and scale.** Wan, Naik and Sutton, ["Learning and planning in average-reward Markov decision processes"](https://arxiv.org/abs/2006.16318) (2021); Antrobius and Zhang, ["On the divergence of differential temporal difference learning without local clocks"](https://arxiv.org/abs/2605.06874) (2026); Naik et al., ["Reward centering"](https://arxiv.org/abs/2405.09999) (2024); van Hasselt et al., ["Learning values across many orders of magnitude"](https://arxiv.org/abs/1602.07714) (Pop-Art, 2016); Amit, Meir and Ciosek, ["Discount factor as a regularizer in reinforcement learning"](https://arxiv.org/abs/2007.02040) (2020).

**Deep networks and recent work.** Kumar et al., ["Implicit under-parameterization inhibits data-efficient deep reinforcement learning"](https://arxiv.org/abs/2010.14498) (2021); Dohare et al., ["Maintaining plasticity in deep continual learning"](https://arxiv.org/abs/2306.13812) (2023); Farebrother et al., ["Stop regressing"](https://arxiv.org/abs/2403.03950) (2024); Elsayed et al., ["Streaming deep reinforcement learning finally works"](https://arxiv.org/abs/2410.14606) (2024); Elelimy and White, ["On adaptive step sizes for eligibility traces in deep reinforcement learning"](https://arxiv.org/abs/2611.29178) (2026); Karimi, Sutton and Sharifnassab, ["Successor-error amplification in temporal-difference learning"](https://arxiv.org/abs/2612.32724) (2026); Li et al., ["On the feature evolution of temporal difference learning"](https://arxiv.org/abs/2611.04158) (2026); Park et al., ["Horizon reduction makes RL scalable"](https://arxiv.org/abs/2506.04168) (2025); Park et al., ["Transitive RL"](https://arxiv.org/abs/2510.22512) (2025); Farebrother et al., ["Temporal difference flows"](https://arxiv.org/abs/2503.09817) (2025); Kazemnejad et al., ["VinePPO"](https://arxiv.org/abs/2410.01679) (2024); Gong et al., ["Segmental advantage estimation"](https://arxiv.org/abs/2601.07320) (2026).

**Not opened again for this edition,** and cited from the earlier one or from the textbooks: Bellman (1957); Howard (1960) for policy iteration; Blackwell, "Discrete dynamic programming" (1962); Robbins and Monro (1951); Ljung (1977); Puterman and Brumelle (1979); Sutton (1988) for TD; Baird (1995); Bradtke and Barto (1996); Tsitsiklis and Van Roy (1997); Ng, Harada and Russell (1999); Borkar and Meyn (2000); Boyan (2002); Lagoudakis and Parr (2003); Parr et al. (2008); Sutton, Maei et al. (2009) for GTD2 and TDC; Ye (2011); Hollanders, Delvenne and Jungers (2012). Of Grześ (2017) only a summary of the page with the abstract was seen.

**Software.** The three reset modes are described from Farama's page on [vector autoreset modes](https://farama.org/Vector-Autoreset-Mode), the two flags from its page linked in the text. Both were read as summaries. Check the version you use.

**Programs.** All programs ran on a CPU. The comparison of TD and Monte Carlo and the neural critic use tiny problems. They show mechanisms and do not rank methods for large tasks.

**Reported questions.** They come from PracHub: [Bellman equations and fundamentals](https://prachub.com/interview-questions/explain-core-ml-and-dl-fundamentals) (DRW), [PPO, Bellman equations, on-policy and off-policy](https://prachub.com/interview-questions/explain-ppo-and-transformer-basics) (XPeng), [the die and the coin](https://prachub.com/interview-questions/solve-probability-and-game-theory-puzzles) (Jane Street), and, without a company, [a list with the decision process and the speed limit](https://prachub.com/resources/q-learning-interview-questions-bellman-targets-terminal-states-and-off-policy-updates). We saw them as summaries of the pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
