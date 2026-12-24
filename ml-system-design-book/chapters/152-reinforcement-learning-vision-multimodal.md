# Reinforcement learning for vision and multimodal systems: stability, exploration, sample efficiency and evaluation at scale

Imagine training a robot hand to catch a moving ball. In a simulator, the program that controls the hand could receive the ball's position and speed as numbers. Give it a camera image instead and it has to work out where the ball is, remember where it was a moment ago and learn when to move. A second camera or a written instruction may give it more information. The learning problem still starts with deciding which parts of those observations matter to the action and what evidence can show that the learned decision is better.

This chapter works from that small example to three kinds of system: visual policies trained in simulators, world models that predict what the camera will show next, and policies that also receive language. It follows one question through these settings: how can we spend fewer interactions learning a policy and still measure what improves on fresh scenes, tasks and runs? The experiments separate failures of perception, exploration and optimisation, since all three can show up as the same flat reward curve.

The next section defines every reinforcement-learning term the chapter uses, with small numbers. Chapters 27 to 31 give the full theory. A reader who can already derive a policy gradient can start at "Why pixels change the problem".

```python
import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)
```

## The vocabulary of reinforcement learning, with small numbers

### Agent, state, action, reward and return

At each step $t$ an **agent** receives information about the world, chooses an **action** $a_t$, and receives a number $r_t$ called the **reward**. The world then changes, and the next step begins. The **state** $s_t$ is the set of variables needed to predict what happens next. For the ball these are the positions and velocities of the ball and the hand. One run from a start to an end is an **episode**, and the list of its states, actions and rewards is a **trajectory** or **rollout**.

The agent should care about the whole episode and not just the next reward. The **return** adds the rewards that follow a step, and gives less weight to later ones:

```math
G_t=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots .
```

The number $\gamma$, between 0 and 1, is the **discount**. Suppose the rewards are 0, 0 and 1, because the ball is caught at the third step, and $\gamma=0.9$. The return from the first step is $0+0.9\times0+0.81\times1=0.81$. Catching it one step earlier would have returned $0.9$, so a discount below 1 favours reaching the goal sooner. It also keeps the sum finite when an episode never ends: with a reward of 1 at every step, the sum is $1/(1-\gamma)=10$. For this reason $1/(1-\gamma)$ is called the *effective horizon*.

A **policy** $\pi(a\mid s)$ gives the probability of each action in each state. The goal is a policy with a large expected return, written $J(\pi)$. The word "expected" means the average over everything random: the policy's own choices, the starting state and the way the world responds.

### Values, and learning a guess from a guess

The **value** $V^\pi(s)$ is the expected return when the agent starts in state $s$ and follows $\pi$. The **action value** $Q^\pi(s,a)$ is the expected return when it first takes action $a$ and follows $\pi$ afterwards. Their difference

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)
```

is the **advantage**. It says how much better action $a$ is than what the policy does on average. Let the policy take left with probability $0.6$ and right with probability $0.4$, and let the action values be 1 and 0. Then $V=0.6\times1+0.4\times0=0.6$. The advantage of left is $+0.4$ and the advantage of right is $-0.6$. Averaged with the policy's own probabilities they give $0.6\times0.4-0.4\times0.6=0$, and this is always so, because the average of $Q$ is $V$.

A value can be estimated by waiting for the end of the episode and recording the return. It can also be estimated after one step, because the return from now on is this reward plus the discounted return from the next state. Averaging both sides gives the **Bellman equation**, $V^\pi(s)=\mathbb E[r+\gamma V^\pi(s')]$, where $s'$ is the next state. Suppose the current guesses are $V(s)=0.5$ and $V(s')=0.7$, the observed reward is 0 and $\gamma=0.9$. The one-step **target** is $0+0.9\times0.7=0.63$. The difference between target and guess is the **temporal-difference error**

```math
\delta=r+\gamma V(s')-V(s)=0.63-0.50=0.13 .
```

With a step size of $0.1$ the new guess is $0.5+0.1\times0.13=0.513$. The target contains another guess, $V(s')$. Learning a guess from a guess is called **bootstrapping**. It lets the agent learn before an episode ends, and it means that an error in one guess can spread to others. An $n$-step target waits longer: it uses $n$ observed rewards and only then a guess, $r_t+\gamma r_{t+1}+\cdots+\gamma^nV(s_{t+n})$. The guess is multiplied by $\gamma^n$, so its error matters less, while the sum of more random rewards varies more from run to run.

**Q-learning** learns the action values of the best policy. Its target is $`r+\gamma\max_{a'}Q(s',a')`$, which assumes that the best action will be taken next. The maximum has a known fault. Suppose two actions are both worth exactly 0, and each estimate is wrong by $+1$ or $-1$ with equal chance. The larger estimate is $+1$ in three of the four equally likely cases and $-1$ in the fourth, so its average is $0.5$ although the true maximum is 0. This **overestimation** is why many methods train two value networks and take the smaller of the two in the target.

### On-policy and off-policy data

A method is **on-policy** when it learns only from data collected by the current policy, and **off-policy** when it can also use data from another policy, such as an older version of itself. Off-policy methods keep past transitions $(s,a,r,s')$ in a **replay buffer** and use each of them many times. When all the data were collected in advance and no new interaction is allowed, the problem is called **offline** reinforcement learning. The policy that collected the data is the **behaviour policy**, and the policy being improved is the **target policy**.

Data from one policy can estimate the return of another if each sample is reweighted. Suppose the behaviour policy chose left and right with probabilities $(0.5,0.5)$ and we want the average reward of the target policy $(0.6,0.4)$, with rewards 1 and 0. Left should count more than it does in the data, by the ratio $0.6/0.5=1.2$, and right should count less, by $0.4/0.5=0.8$. The reweighted average is $0.5\times1.2\times1+0.5\times0.8\times0=0.6$, which is the correct answer. The factor $\rho=\pi(a\mid s)/\mu(a\mid s)$, target probability over behaviour probability, is the **importance ratio**. Over a sequence of actions the ratios multiply, and a product of many ratios can become very large or very small. The chapter returns to this problem several times.

### Improving the policy directly

A **policy gradient** method changes the parameters $\theta$ of the policy in the direction that increases $J$. Take a policy that chooses among actions by a softmax: each action $a$ has a number $\theta_a$, called a logit, and $\pi(a)=e^{\theta_a}/\sum_be^{\theta_b}$. In a one-step problem with reward $r(a)$ the objective is $J=\sum_a\pi(a)r(a)$. Its derivative needs one identity. The derivative of a logarithm is $\nabla\log\pi=\nabla\pi/\pi$, so $\nabla\pi(a)=\pi(a)\nabla\log\pi(a)$. Substituting,

```math
\nabla J=\sum_a r(a)\nabla\pi(a)=\sum_a\pi(a)\thinspace r(a)\nabla\log\pi(a)=\mathbb E_{a\sim\pi}\big[r(a)\nabla\log\pi(a)\big].
```

The last form is an average over actions the policy takes, so it can be estimated by acting and recording rewards. This estimator is called **REINFORCE**.

*By hand.* Use the probabilities $(0.6,0.4)$ and the rewards $(1,0)$ again. For a softmax, the derivative of $\log\pi(a)$ with respect to the logit of left is $1-\pi(\mathrm{left})$ if left was taken and $-\pi(\mathrm{left})$ otherwise, here $0.4$ and $-0.6$. A sample is therefore $1\times0.4=0.4$ with probability $0.6$ and $0\times(-0.6)=0$ with probability $0.4$. The average is $0.24$: the logit of left should rise.

A reward of 1 only says that left was good if we know what the alternative gives. Subtracting a **baseline** $b$ that does not depend on the action uses this comparison, and leaves the average unchanged because $\sum_a\pi(a)\nabla\log\pi(a)=\nabla\sum_a\pi(a)=\nabla1=0$. Take $b=0.6$, the value of the policy. The samples become $(1-0.6)\times0.4=0.16$ and $(0-0.6)\times(-0.6)=0.36$, and the average is $0.6\times0.16+0.4\times0.36=0.24$ as before. The variance, the average square minus the square of the average, falls from $0.6\times0.16-0.0576=0.0384$ to $0.0672-0.0576=0.0096$. The same direction is now found with a quarter of the variance. Reward minus value is the advantage, so methods that learn a value network for this purpose multiply the score by an advantage. They are called **actor–critic** methods: the policy is the actor and the value network is the critic.

### Keeping each update small

One batch of data should support several gradient steps, but after the first step the policy has changed and the data come from the old one. **PPO**, proximal policy optimisation, corrects with the ratio $\rho$ of new to old probability and then limits how much can be gained by changing it:

```math
L^{\mathrm{clip}}=\min\big(\rho A,\ \mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\big),
```

where $\mathrm{clip}(\rho,l,u)$ replaces $\rho$ by the nearest number between $l$ and $u$. Let $\epsilon=0.2$ and $A=2$. At $\rho=1.1$ both terms equal $2.2$, and raising the probability of this good action still raises the objective. At $\rho=1.5$ the terms are $3.0$ and $2.4$; the smaller is $2.4$, it does not change with $\rho$, and its gradient is zero. The action has already been made likely enough for this batch. With $A=-2$ and $\rho=1.5$ the terms are $-3.0$ and $-2.4$. The minimum is $-3.0$, which still depends on $\rho$, so a bad action whose probability went up by mistake is still pushed down.

The change between two policies is usually measured by the **Kullback–Leibler divergence**, $\mathrm{KL}(\mu\Vert\pi)=\sum_a\mu(a)\log\frac{\mu(a)}{\pi(a)}$. For $\mu=(0.5,0.5)$ and $\pi=(0.6,0.4)$ it is $0.5\log(0.5/0.6)+0.5\log(0.5/0.4)=-0.0912+0.1116=0.0204$. It is zero only when the two policies are equal. Logarithms in this chapter are natural, so the unit is the **nat**.

### Copying a teacher, and why it is not the same thing

**Behaviour cloning** trains the policy by supervised learning on pairs of observation and expert action. It needs no reward. It also gives no information about states the expert never visited. If a cloned policy makes a mistake with probability $0.01$ at each step, a run of 200 steps contains no mistake with probability $0.99^{200}=0.134$. After the first mistake the policy may be in a state that no demonstration covers, where further mistakes are more likely. Reinforcement learning visits the states its own mistakes lead to and receives rewards there. It pays for this with interaction. Many of the systems in this chapter therefore start by cloning and continue with rewards.

## Why pixels change the problem

An **observation** is what the agent receives, and it can differ from the state. If the agent receives positions and velocities, it can learn a policy on those numbers. If it receives pixels, it must also learn a **representation**: a shorter list of numbers, typically made by an image encoder, that keeps the information needed for action. Four difficulties follow.

**A single frame may be ambiguous.** A photograph of a ball in the air looks the same whether the ball is moving left or right. When the information needed to decide is spread over several observations, the problem is called **partially observable**. Two repairs are common. *Frame stacking* gives the network the last few images together. If the ball was at column 10 in the previous frame and is at column 13 now, the pair shows a speed of 3 columns per frame. A stack of four frames remembers exactly three frames back and nothing earlier. A *recurrent state*, or attention over past observations, can keep an event from much earlier, such as which drawer an object was put in. It is harder to train, because the network has to learn what to remember. When stored sequences are replayed, the recurrent state saved with them was computed by older weights, so implementations store it and first run the network over a few steps without learning from them (a *burn-in*) to bring it up to date. Use a short stack when the missing information is a velocity, and memory when it is an event.

**A reward is a weak teaching signal for an image encoder.** A supervised object detector is told for every image what was in it. An agent that receives a single reward at the end of a 200-step episode gets one number for 200 images. The targets it learns from also move: a bootstrapped target contains the network's own guess, and new actions lead to different observations. For this reason many methods add a second training objective on the images themselves, which supplies information while rewards and values are still unreliable.

**Value estimates can become unstable.** Three ingredients are each useful and are dangerous together. A *function approximator*, such as a neural network, shares parameters between inputs, so correcting one value changes others. *Bootstrapping* copies those changes into the targets. *Off-policy* data mean that some values are corrected rarely or never. The combination is called the **deadly triad**. Two states and one parameter show how it fails. Let the values be $V(s_1)=w$ and $V(s_2)=2w$, let $s_1$ lead to $s_2$ with reward 0, and update only $s_1$, as a buffer with few visits to $s_2$ would do. The target for $w$ is $\gamma\times2w=1.8w$ at $\gamma=0.9$. Every update pulls $w$ toward a number $1.8$ times as large, which grows with it. All true values are 0, yet from any other start $w$ grows without limit. If $s_2$ were also updated, toward its true value 0, its error would push $w$ back. Three repairs act at different places. A *target network*, a slowly updated copy, makes the targets move more slowly. Taking the smaller of two value estimates reduces overestimation. An $n$-step target multiplies the guess by $\gamma^n$.

**Image data cost memory.** An 84 by 84 grey image with one byte per pixel takes $84\times84=7{,}056$ bytes. A stored transition contains the stack of four frames before the action and the stack after it, so it takes $2\times4\times7{,}056=56{,}448$ bytes. A million transitions need about 56 GB for images alone. Adjacent stacks share almost all their frames. Storing each frame once, and rebuilding the stacks from frame numbers when a batch is drawn, needs about one new frame per transition, which is close to 7 GB. The exact count includes episode boundaries and other fields. Storing the full pairs as 32-bit floating-point numbers multiplies the first figure by four, to about 226 GB. Memory therefore limits how large the replay buffer can be, how many frames the data-collecting processes can send, and how many experiments a team can afford.

## Data augmentation and self-supervised objectives

### Random shifts

One of the most effective techniques for learning control from pixels is also one of the simplest: move the image by a few pixels before each update. The reason is that the camera's framing should not matter. If the ball and the hand both appear three pixels further to the right, the best action is the same. A convolution slides one filter over all positions, but the fully connected layer that follows has separate weights for each position. An encoder of that form has to see an object in many places before it responds to it in the same way everywhere. A shifted copy of an image shows it another place at no cost in interaction.

[RAD](https://arxiv.org/abs/2004.14990) (Laskin et al., 2020) applied such changes to observations drawn from the replay buffer and found that random cropping alone made two standard methods, SAC and PPO, competitive from pixels with methods that used much more machinery. [DrQ](https://arxiv.org/abs/2004.13649) (Kostrikov, Yarats and Fergus, 2021) used random shifts: widen the image by a few pixels by repeating its border, then cut out a window of the original size at a random position. It also averaged the value targets over several shifted copies. [DrQ-v2](https://arxiv.org/abs/2107.09645) (Yarats et al., 2022) combined shifts with a deterministic actor–critic method, $n$-step returns and exploration noise that decreases on a schedule. It solved humanoid locomotion from pixels in the DeepMind Control Suite, which earlier methods without a world model had not done.

The laboratory's shift function widens the image by three pixels on each side and cuts at a separate random offset for each image. The test places one bright pixel and checks that it moves by the sampled offset, so the operation is a pure translation.

```python
def random_shift(x, pad=3, gen=None):
    """x: (B, C, H, W). Replicate-pad by `pad` and crop back at a random offset per image."""
    B, C, H, W = x.shape
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (B,), generator=gen)
    oy = torch.randint(0, 2 * pad + 1, (B,), generator=gen)
    rows = (oy[:, None] + torch.arange(H)[None, :])                      # (B, H)
    cols = (ox[:, None] + torch.arange(W)[None, :])                      # (B, W)
    idx_b = torch.arange(B)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[idx_b, rows[:, :, None], cols[:, None, :]]  # (B, H, W, C)
    return out.permute(0, 3, 1, 2), ox - pad, oy - pad

g = torch.Generator().manual_seed(0)
img = torch.zeros(2, 1, 12, 12); img[:, 0, 5, 6] = 1.0
aug, dx, dy = random_shift(img, gen=g)
for b in range(2):
    r, c = (aug[b, 0] == 1).nonzero()[0].tolist()
    assert (r, c) == (5 - dy[b].item(), 6 - dx[b].item())               # a pure translation of the content
print("random shift is a translation; offsets", dx.tolist(), dy.tolist())
```

### What the shifts buy in a small problem

The laboratory uses a problem small enough for a CPU. Each episode shows a noisy 24 by 24 image that contains one of four shapes at a random position: a horizontal bar, a vertical bar, a plus sign or a hollow square. The agent names the shape and receives reward 1 if it is right. Each episode has one step, so there is no question of which earlier action deserves the credit. A one-step problem of this kind is called a **contextual bandit**. It isolates the learning of the representation, and it shows the mechanism without being a benchmark.

The agent is a small convolutional network that predicts the reward of each of the four answers. It explores by the **epsilon-greedy** rule: with probability $\epsilon$ it answers at random, otherwise it gives the answer with the highest predicted reward. Here $\epsilon$ falls from 1 to $0.1$ over the first 250 interactions. After each interaction it takes one gradient step on 32 stored examples, with or without random shifts. After 500 interactions the greedy answers are tested on 1,000 new images. Each condition is run with ten seeds.

```python
H = 24
def draw(cls, rng):
    im = np.zeros((H, H), np.float32)
    r, c = rng.integers(3, H - 4, size=2)
    if cls == 0: im[r, c - 3:c + 4] = 1                                  # horizontal bar
    elif cls == 1: im[r - 3:r + 4, c] = 1                                # vertical bar
    elif cls == 2: im[r, c - 2:c + 3] = 1; im[r - 2:r + 3, c] = 1         # plus
    else: im[r - 2:r + 3, c - 2:c + 3] = 1; im[r - 1:r + 2, c - 1:c + 2] = 0  # hollow square
    return im + rng.normal(0, 0.25, im.shape).astype(np.float32)

class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, stride=2); self.c2 = nn.Conv2d(16, 16, 3)
        self.head = nn.Linear(16 * 9 * 9, 4)
    def forward(self, x):
        return self.head(F.relu(self.c2(F.relu(self.c1(x)))).flatten(1))

def train(seed, augment, steps=500, batch=32):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    q = QNet(); opt = torch.optim.Adam(q.parameters(), lr=1e-3)
    obs, acts, rews = [], [], []
    for t in range(steps):
        cls = int(rng.integers(4)); o = draw(cls, rng)
        eps = max(0.1, 1 - t / 250)
        if rng.random() < eps: a = int(rng.integers(4))
        else:
            with torch.no_grad(): a = int(q(torch.from_numpy(o)[None, None]).argmax())
        obs.append(o); acts.append(a); rews.append(float(a == cls))
        if t >= batch:
            i = rng.integers(0, len(obs), batch)
            x = torch.from_numpy(np.stack([obs[j] for j in i]))[:, None]
            if augment: x = random_shift(x, gen=gen)[0]
            qa = q(x).gather(1, torch.tensor([acts[j] for j in i])[:, None]).squeeze(1)
            loss = F.mse_loss(qa, torch.tensor([rews[j] for j in i]))
            opt.zero_grad(); loss.backward(); opt.step()
    test = np.random.default_rng(10_000 + seed)
    cls = test.integers(4, size=1000)
    x = torch.from_numpy(np.stack([draw(int(k), test) for k in cls]))[:, None]
    with torch.no_grad(): greedy = q(x).argmax(1).numpy()
    return float(np.mean(greedy == cls))

t0 = time.time()
seeds = range(10)
plain = np.array([train(s, False) for s in seeds])
shift = np.array([train(s, True) for s in seeds])
print("greedy success after 500 interactions: no augmentation", np.round(plain, 3), "\n  random shift", np.round(shift, 3))
print("means %.3f vs %.3f (%.0f s)" % (plain.mean(), shift.mean(), time.time() - t0))
```

Without shifts the average success is $0.311$, barely above the $0.25$ of guessing. With shifts it is $0.697$, and the shifted agent is better on every seed.

The next block asks whether the first agent is unable to learn or only slow, using three seeds for each number. It reaches $0.400$, $0.531$ and $0.761$ after 1,000, 2,000 and 4,000 interactions. The agent with shifts reaches $0.943$, $0.994$ and $0.997$. After 4,000 interactions the first agent is still below what the second had at 1,000, so for this level of success the shifts save more than a factor of four in interactions. The size of the gain belongs to this task, where position is the main source of variation. On standard benchmarks the gains are large but depend on the task.

```python
r = np.random.default_rng(1)
m3 = [shift[r.choice(10, 3, False)].mean() for _ in range(20000)]
print("3-seed estimates of the augmented mean: 2.5-97.5%% range [%.3f, %.3f]" % tuple(np.percentile(m3, [2.5, 97.5])))
for steps in (1000, 2000, 4000):
    print("%5d interactions: no augmentation %.3f, random shift %.3f" % (steps,
          np.mean([train(s, False, steps=steps) for s in range(3)]), np.mean([train(s, True, steps=steps) for s in range(3)])))
```

The first line of that output matters for research practice. Three of the ten shifted runs, drawn at random again and again, give means from $0.599$ to $0.785$ in the central 95 percent of draws. Almost 20 percentage points can come from the choice of three seeds alone.

An augmentation can also remove information. A crop may cut out the object. A colour change hurts when the instruction says "the red cup". A horizontal flip exchanges left and right, so it is wrong unless the action is flipped as well. The question to ask is always the same: would the correct action still be correct after this change?

### Why shifts work: a penalty on inconsistent answers

Take one stored example with observation $x$, action $a$ and a fixed target $y$. Let $g$ be a random shift, and let the network's prediction on the shifted image be $Q(gx,a)$. Suppose two shifts are possible, the predictions are $0.4$ and $0.8$, and the target is $0.5$. The average squared error is $\frac12(0.01+0.09)=0.05$. The average prediction is $0.6$. Its squared error is $0.01$, and the predictions vary around it with variance $\frac12(0.04+0.04)=0.04$. The two numbers add to $0.05$. This is no accident.

Write $\bar Q=\mathbb E_g[Q(gx,a)]$ for the average prediction. Add and subtract it inside the error:

```math
Q(gx,a)-y=\big(Q(gx,a)-\bar Q\big)+\big(\bar Q-y\big).
```

Now square and average over $g$. Squaring gives the two squares and twice the product. In the product, the second bracket does not depend on $g$ and the first has average zero by the definition of $\bar Q$, so the product averages to zero. What remains is

```math
\mathbb{E}_{g}\big[(Q(gx,a)-y)^2\big]=
\big(\bar Q-y\big)^2+\mathop{\mathrm{Var}}\nolimits _{g}\big[Q(gx,a)\big].
```

Training on shifted images therefore asks for two things: the right answer on average, and the same answer for every shift. The second term is a penalty that nobody had to write down. It helps when the target really is the same for all shifts. When the correct action depends on the absolute position in the image, the penalty pushes toward a wrong answer.

DrQ also averages the target over $K$ shifted copies of the next image, $`y=r+\frac{\gamma}{K}\sum_{k=1}^KV(g_kx')`$. For independent shifts of the same $x'$, the variance of the average is the variance of one copy divided by $K$. This reduces only the variation that the shifts themselves cause.

### Objectives that need no reward

A **self-supervised** objective builds its targets from the observations. Three families are in use.

*Tell images apart.* [CURL](https://arxiv.org/abs/2004.04136) (Laskin, Srinivas and Abbeel, 2020) makes two augmented copies of the same image close in the representation and copies of different images far apart. This is a contrastive loss, explained in Chapter 25. Later comparisons found that much of its benefit could be obtained from the augmentation alone.

*Predict your own future.* [SPR](https://arxiv.org/abs/2007.05929) (Schwarzer et al., 2021) learns to predict its own representation of the images several steps ahead, given the actions. To predict the next representation, the present one has to contain what the dynamics depend on. The targets come from a slowly moving average of the encoder. SPR substantially improved results on Atari 100k, a benchmark that allows 100,000 agent steps, about two hours of play.

*Rebuild the image, or solve side tasks.* Reconstructing the image also gives the encoder a signal, but the loss counts every pixel, so it spends effort on a textured background as well as on the ball. [UNREAL](https://arxiv.org/abs/1611.05397) (Jaderberg et al., 2017) showed earlier that side tasks such as predicting the next reward help an agent.

### Encoders trained elsewhere

The encoder can also be trained beforehand on large image or video collections and then be kept fixed or trained further. [R3M](https://arxiv.org/abs/2203.12601), for example, was trained on videos that people recorded of their own daily activities, with one objective that places frames close in time close together and another that ties video to language. Results have been mixed. Such encoders help when little task data are available and the images resemble the training videos. A careful study by [Hansen et al. (2023)](https://arxiv.org/abs/2212.05749) found that learning from scratch with augmentation and good tuning was competitive with fixed pretrained encoders on several manipulation and locomotion benchmarks. A pretrained encoder is therefore a strong candidate to test and not a guaranteed gain, and the from-scratch comparison deserves the same tuning effort.

### Bisimulation: merge what behaves the same

Two camera images show the same ball and hand, one in front of a white wall and one in front of a moving curtain. A representation should treat them as the same. The idea that makes "the same" precise is **bisimulation**. Two states are *bisimilar* when, for every action, they give the same reward and lead with the same probabilities to states that are themselves bisimilar. Nothing about the appearance enters. Bisimilar states have equal optimal values, so merging them loses nothing that a decision needs.

Exact equality is too strict for learned models. Ferns, Panangaden and Precup (2004) replaced it by a distance. For a fixed policy the distance between two states is the difference of their rewards plus the discounted distance between where they go next.

*By hand.* States A and B give rewards 1 and $0.7$. Both then move to the same state C. Their distance is $|1-0.7|+\gamma\times0=0.3$. Now let state D give reward 1, as A does, and always move to B, and let state E give reward 1 and always move to A. With $\gamma=0.9$ the distance from D to E is $|1-1|+0.9\times0.3=0.27$. The two states look equal at the first step and differ in what follows, and the distance sees this.

When the next state is random, "the distance between where they go" needs a distance between two probability distributions. The **Wasserstein-1 distance** $W_1$ is the smallest average distance by which probability must be moved to turn one distribution into the other. Let $r^\pi(s)$ be the average reward and $P^\pi(\cdot\mid s)$ the distribution of the next state under the policy $\pi$. The metric $d^\pi$ is the function that satisfies

```math
d(s_i,s_j)=\left|r^\pi(s_i)-r^\pi(s_j)\right|+\gamma W_1\left(P^\pi(\cdot\mid s_i),P^\pi(\cdot\mid s_j);d\right),
```

where the last $d$ says that moving probability is itself charged by the distance being defined. The definition refers to itself, as the Bellman equation does, and is solved in the same way: start with $d=0$ and apply the right side repeatedly. If two candidate distances differ by at most $c$ anywhere, the transport costs differ by at most $c$, so after one application the results differ by at most $\gamma c$. Each round shrinks the disagreement by $\gamma$, hence there is exactly one solution and the iteration finds it.

This distance limits how different the values can be: $|V^\pi(s_i)-V^\pi(s_j)|\le d^\pi(s_i,s_j)$. The reason follows the definition step by step. Start with $V=0$, for which the inequality holds. Suppose it holds for some guess $V$, and apply one Bellman update to both states. The two new values differ by at most the difference in rewards plus $\gamma$ times the difference in the average of $V$ over the next states. Pair up the probability of the two next-state distributions in the cheapest way. Within each pair the values differ by at most the distance of the pair, by assumption, so the averages differ by at most the transport cost $W_1$. The new difference is therefore at most the right side of the definition, which equals $d^\pi(s_i,s_j)$. The inequality survives every update, and the updates lead to $V^\pi$. In the example, D is worth $1+0.9V(\mathrm B)$ and E is worth $1+0.9V(\mathrm A)$. As $V(\mathrm A)-V(\mathrm B)=0.3$, they differ by $0.27$, and here the limit is reached exactly.

[Deep bisimulation for control](https://arxiv.org/abs/2006.10742), DBC (Zhang et al., 2021), trains an encoder $\phi$ so that $\Vert\phi(s_i)-\phi(s_j)\Vert_1$ approximates such a distance for pairs in a batch. The next-state distributions are predicted by a learned model as Gaussians with independent coordinates, and DBC uses the Wasserstein-2 distance, the square root of the smallest average *squared* distance, because it has a simple formula in that case. Let the means be $\mu_i,\mu_j$ and the standard deviations $\sigma_i,\sigma_j$. Drive both Gaussians with the same standard normal draw $\varepsilon$, which is the cheapest pairing here. In each coordinate the difference is $(\mu_i-\mu_j)+(\sigma_i-\sigma_j)\varepsilon$. Its average square is $(\mu_i-\mu_j)^2+(\sigma_i-\sigma_j)^2$, because $\mathbb E[\varepsilon]=0$ removes the product and $\mathbb E[\varepsilon^2]=1$. Summed over coordinates,

```math
W_2^2=\Vert\mu_i-\mu_j\Vert_2^2+\Vert\sigma_i-\sigma_j\Vert_2^2 .
```

With means 1 and 4 and standard deviations 2 and 6, the distance is $\sqrt{9+16}=5$. The formula needs independent coordinates; correlated Gaussians need the full covariance matrices. The target of the regression is treated as a constant (a *stop gradient*), so the encoder cannot reduce its loss by moving the target.

In control tasks with natural videos in the background, DBC was more robust than encoders trained by reconstruction. Its weakness can be read from the definition. If the reward is zero everywhere the agent has been, the distance is zero between all states. The encoder is then told that every state is the same and learns nothing. Errors of the learned model also enter the target directly. Bisimulation objectives are therefore most useful when rewards are frequent enough to tell states apart.

### Self-prediction: why the representation does not become zero

SPR trains an encoder to predict its own next representation. There is an easy way to cheat: map every image to zero, and every prediction is right. Why does training not find it? A linear model answers the question exactly.

Give each of $n$ states a row of $k$ numbers, its representation, and stack the rows in a matrix $\Phi$ of size $n\times k$. Let $P$ be the $n\times n$ matrix of transition probabilities under the policy. Row $i$ of $P\Phi$ is then the average representation of the state that follows $i$. A linear predictor $W$, of size $k\times k$, tries to compute it from the present: $\Phi W\approx P\Phi$. The error matrix is $E=\Phi W-P\Phi$, and the loss is half the sum of its squared entries.

Assume that the predictor learns much faster than the encoder, so that at every moment it is the best predictor for the current $\Phi$. For a least-squares fit, "best" means that the error is orthogonal to the inputs: $\Phi^\top E=0$. (If some column of $\Phi$ had a nonzero product with the error, a small change of $W$ would reduce the loss.)

Now let the encoder follow the gradient with the target $P\Phi$ held constant. The gradient of the loss with respect to the $\Phi$ in $\Phi W$ is $EW^\top$, so $\dot\Phi=-EW^\top$, where the dot is the rate of change in training time. Look at the matrix $\Phi^\top\Phi$. Its diagonal holds the squared lengths of the $k$ columns, and its other entries hold their dot products. By the product rule its rate of change is $\Phi^\top\dot\Phi$ plus the transpose of the same matrix, and

```math
\Phi^\top\dot\Phi=-(\Phi^\top E)W^\top=0 .
```

The lengths and dot products of the columns do not change at all. A representation that does not start at zero cannot reach zero, and columns that start in different directions cannot become equal.

The stopped gradient is what makes this work. If the gradient also flows through the target, $\dot\Phi$ gains the term $P^\top E$, and $\Phi^\top\dot\Phi$ becomes $(P\Phi)^\top E$. The error $E$ is minus the part of $P\Phi$ that the columns of $\Phi$ cannot express. Write $\Pi_\Phi$ for the matrix that projects onto what they can express. Then

```math
\frac{d}{dt}\Phi^\top\Phi=-2(P\Phi)^\top(I-\Pi_\Phi)(P\Phi).
```

The right side is minus twice the matrix of squares and products of the unexplained part, so no length can grow. The representation shrinks until its future is exactly predictable, and one way to be predictable is to carry little information.

Which representation does the first rule find? The analysis of [Tang et al. (2023)](https://arxiv.org/abs/2212.03319) relates its stable points to the leading eigenvectors of $P$. An eigenvector $u$ with eigenvalue $\lambda$ is a pattern over the states that the dynamics multiply by $\lambda$ in one step: with $\lambda$ near 1 it changes slowly. Slow patterns matter for values. If the reward is such a pattern, $r=u$, its expected size after $t$ steps is $\lambda^tu$, and the value is $\sum_t\gamma^t\lambda^tu=u/(1-\gamma\lambda)$. At $\gamma=0.99$ a pattern with $\lambda=1$ is multiplied by 100, and one with $\lambda=0.5$ by about 2. The slow patterns therefore make up most of a typical value function, and a representation that contains them makes values easy to express.

The laboratory runs both rules on a chain of 30 states with $k=3$. With the stopped gradient, $\Phi^\top\Phi$ changes by a relative $7\times10^{-3}$ over 20,000 steps, which is the error of taking steps of finite size. The learned directions agree with those of the three largest eigenvalues, 1, $0.627$ and $0.581$; the cosine of the largest angle between the two subspaces is $1.000$. With the full gradient $\Phi^\top\Phi$ shrinks by 73 percent, and the representation settles on patterns with eigenvalues $0.369$, $0.332$ and $0.244$, at a right angle to the leading ones (cosine $0.000$).

The conservation of $\Phi^\top\Phi$ was proved above, for the linear model with a fast predictor. The agreement with the leading eigenvectors is an observation in this run that matches the cited analysis. Nonlinear encoders, slowly moving targets and imperfect predictors weaken both statements. This is why practical systems also normalise the representations and monitor how many directions they use.

```python
sp = np.random.default_rng(1524)
n_sp, k_sp = 30, 3
S_sp = sp.random((n_sp, n_sp)) ** 4; S_sp = (S_sp + S_sp.T) / 2; np.fill_diagonal(S_sp, 0)
c_sp = S_sp.sum(1).max() * 1.05
P_sp = S_sp / c_sp + np.diag(1 - S_sp.sum(1) / c_sp)          # symmetric, rows sum to 1 (reversible chain)
evals_sp, evecs_sp = np.linalg.eigh(P_sp)
top_sp = evecs_sp[:, np.argsort(-np.abs(evals_sp))[:k_sp]]    # leading eigenvectors by |eigenvalue|
def self_predictive(stop_grad, steps=20_000, eta=0.05):
    Phi = sp.normal(size=(n_sp, k_sp)) / np.sqrt(n_sp)
    G0 = Phi.T @ Phi
    for _ in range(steps):
        W = np.linalg.solve(Phi.T @ Phi, Phi.T @ P_sp @ Phi)    # predictor at its least-squares optimum
        err = Phi @ W - P_sp @ Phi
        Phi -= eta * (err @ W.T if stop_grad else err @ W.T - P_sp.T @ err)
    Qb, _ = np.linalg.qr(Phi)
    cos = np.linalg.svd(Qb.T @ top_sp, compute_uv=False)        # cosines of principal angles to the top eigenspace
    return np.linalg.norm(Phi.T @ Phi - G0) / np.linalg.norm(G0), cos.min(), np.sort(np.linalg.eigvals(W).real)[::-1]
for sg in (True, False):
    drift, cmin, lam_W = self_predictive(sg)
    print("%-21s change of Phi^T Phi %.1e (relative), min cosine to top-%d eigenspace %.3f, eigenvalues captured %s"
          % ("semi-gradient (stop)" if sg else "full gradient", drift, k_sp, cmin, np.round(lam_W, 3)))
    if sg: assert drift < 0.02 and cmin > 0.99
print("leading eigenvalues of P", np.round(np.sort(np.abs(evals_sp))[::-1][:k_sp], 3))
```

## The levers of sample efficiency

**Sample efficiency** is the amount of interaction with the environment needed to reach a given level of performance. It matters most where interaction is expensive: real robots, real users, slow simulators, long model rollouts. Where simulation is cheap and runs in thousands of copies, elapsed time and computing cost matter more, and a method that wastes samples can be the better choice. There are seven places to intervene.

### Reuse each interaction more often

An off-policy method can draw the same stored transition many times. The **replay ratio** is the number of gradient updates per environment step. Raising it from 1 to 8 gives eight times as much learning per interaction, and eight times the computing.

It also has a limit. Early in training the buffer holds little data. Many updates on it fit the network tightly to those first experiences, and the network then learns less from what comes later. [Nikishin et al. (2022)](https://arxiv.org/abs/2205.07802) called this the **primacy bias**. Their repair is blunt: every so often, reinitialise the last layers or the whole network and keep the buffer. The new network relearns quickly from all the stored data, with no preference for the oldest. [D'Oro et al. (2023)](https://openreview.net/forum?id=OpC-9aBBVJe) showed that with resets the replay ratio can be raised much further. [BBF](https://arxiv.org/abs/2305.19452) (Schwarzer et al., 2023) combined larger networks, a high replay ratio, resets and other refinements, and reported human-level aggregate performance on Atari 100k.

### Give the encoder more signal, or learn a model

Augmentation, self-supervised objectives and pretrained encoders were the subject of the previous section. Learning a model of the environment and practising inside it is the subject of the section on world models. A model can be far more sample efficient when the dynamics can be learned well.

### Start from data that already exist

Demonstrations, or the logs of earlier policies, can train the policy and the values before any new interaction. This is **offline-to-online** learning, and it has a characteristic failure: performance drops as soon as online training starts.

*The mechanism in numbers.* An offline method cannot check the value of actions that are missing from the data, so a careful one estimates them low. CQL (Chapter 30) does this by pushing down the values of actions outside the data. Suppose the good action is truly worth 5 and is estimated at 2, and a poorer action is truly worth 3 and is estimated at $1.5$. The order is right, so the offline policy acts well. Online, the agent tries the poorer action once, sees a return of 3, and raises its estimate to 3. The poorer action now looks better than the good one, which is still held at 2, and the policy switches to it. The values recover only after the good action has been tried again often enough, and that interaction was wasted.

[Cal-QL](https://arxiv.org/abs/2303.05479) (Nakamoto et al., 2023) limits the pessimism from below by the value of a reference policy, which can be estimated by the returns seen in the data. If the data-collecting policy earned 4 from this state, the good action is not pushed below 4, and one return of 3 does not change the choice. [RLPD](https://arxiv.org/abs/2302.02948) (Ball et al., 2023) skips offline pretraining. It trains an off-policy agent from the start with batches that are half stored data and half new data, a high replay ratio, layer normalisation in the critic to limit wild values for unseen actions, and several critics. This simple recipe matched or beat more complicated ones on the benchmarks it was tested on.

The choice depends on the data. Many good demonstrations favour pretraining and careful fine-tuning. Mixed or poor data favour RLPD-style mixing.

### Use more information during training than at deployment

A simulator knows the exact position of the ball. The robot will not. Nothing forbids using the exact position while training, as long as the final policy does not need it. Such information is called **privileged**.

In an **asymmetric actor–critic** ([Pinto et al., 2017](https://arxiv.org/abs/1710.06542)) the actor receives images and the critic receives the simulator state. The critic is discarded after training, so its inputs are free. It has an easier regression problem, and the actor gets better advantages.

In **teacher–student** training a teacher policy is first trained by reinforcement learning on the state, which is fast because no image encoder is involved. A student that sees images is then trained to give the teacher's action. The student itself drives the robot while the teacher labels what it should have done, so the training data contain the states that the student's own mistakes lead to. This last step is the DAgger algorithm of Chapter 30.

The limit appears when the student cannot see what the teacher uses. Let an obstacle's free side be known to the teacher and hidden from the camera. The teacher passes on the left in half of the cases and on the right in the other half. A student trained with squared error learns the average, which is to drive straight into the obstacle. The teacher also never demonstrates looking for the missing information, because it never misses it. In such cases the student needs memory, a policy that can represent several distinct actions, or further reinforcement learning from its own observations.

### Learn from failures by changing the goal

When the task is to reach a given goal, a failed episode is a successful demonstration of reaching some other place. If the hand was asked to go to position 7 and ended at position 4, the episode can be stored a second time with the goal changed to 4 and the reward changed to success. This is **hindsight experience replay** ([Andrychowicz et al., 2017](https://arxiv.org/abs/1707.01495)). It needs a policy that receives the goal as an input and a reward that can be recomputed for any goal.

### Explore better

An agent that never reaches a rewarding state learns nothing, however well it reuses its data. A later section covers exploration.

### Change the problem

The formulation can matter more than the algorithm. A policy that outputs small movements of the hand has an easier problem than one that outputs motor torques, because "move left" means the same in every arm position. A **curriculum** starts with a ball that rolls slowly toward the hand and raises the difficulty as success grows. Rewards for partial progress, demonstrations and higher-level actions act in the same way. Such changes can reduce the interaction needed by orders of magnitude, and they should be tried before a more elaborate algorithm.

## Plasticity: losing and restoring the ability to learn

### What is lost

In supervised learning the targets are fixed. In reinforcement learning the network faces a sequence of regression problems: targets change as the value estimate changes, and data change as the policy changes. A network trained on such a sequence can lose the ability to fit new targets although it has as many parameters as before. This is the **loss of plasticity**.

[Dohare et al. (2024)](https://www.nature.com/articles/s41586-024-07711-7) trained standard networks on long sequences of tasks, built from ImageNet, CIFAR-100 and reinforcement-learning problems. The networks gradually lost plasticity until they learned no better than a shallow network. The primacy bias above is the same phenomenon seen from the side of the replay ratio.

### How to see it

*Dormant units.* A ReLU unit outputs zero whenever its input is negative. If its input is negative for every image, its output is always zero, its gradient is always zero, and it cannot recover by gradient descent. [Sokar et al. (2023)](https://arxiv.org/abs/2302.12902) give each unit a score: its average absolute output divided by the average over the units of its layer. If four units have average outputs 4, $0.01$, 2 and 2, the layer average is $2.0025$ and the scores are about $2.0$, $0.005$, $1.0$ and $1.0$. A unit is called dormant when its score is below a small threshold. With $0.025$, one unit in four is dormant.

*Lost directions.* The units may all be active and still carry the same information. Collect the layer's outputs for a batch in a matrix, one row per input, and compute its singular values $\sigma_1\ge\sigma_2\ge\cdots$. They measure how much the outputs vary along independent directions (Chapter 1). Turn them into fractions $p_k=\sigma_k/\sum_j\sigma_j$ and define the **effective rank** as $\exp(-\sum_kp_k\log p_k)$. Four equal singular values give $p_k=1/4$ and an effective rank of exactly 4. One nonzero singular value gives 1. The values 3 and 1 give fractions $0.75$ and $0.25$ and an effective rank of $e^{0.562}=1.75$, somewhat less than two directions. [Kumar et al. (2021)](https://arxiv.org/abs/2010.14498) linked a low rank of the features in bootstrapped learning to poor performance.

*Large weights and old optimiser state.* Weights and the inputs of units tend to grow during long training. A fixed step size then becomes relatively smaller, and the loss surface becomes sharper ([Lyle et al., 2023](https://arxiv.org/abs/2303.01486)). Adam also carries running averages of gradients that belong to earlier targets.

These causes interact. No single measurement predicts the loss of plasticity in every setting, and there is no settled theory.

### How to restore it

A **reset** reinitialises the last layers or the whole network and keeps the buffer. Performance drops and then recovers quickly.

**Shrink and perturb** ([Ash and Adams, 2020](https://arxiv.org/abs/1910.08475)) is a partial reset. It replaces the weights $\theta$ by $\lambda\theta+(1-\lambda)\theta_0$, where $\theta_0$ is a new random initialisation. With $\lambda=0.8$ a weight of 5 and a fresh value of $-0.2$ give $0.8\times5+0.2\times(-0.2)=3.96$. Large weights shrink, dead units receive new input weights, and most of what was learned survives.

**Continual backpropagation**, proposed by Dohare et al., keeps a usefulness score for each unit, based on the size of its output and of the weights that read it. It keeps reinitialising a small fraction of the least useful units that are old enough to be judged.

**Normalisation** keeps the inputs of each layer at a stable scale. Layer normalisation in the critic is the common choice. The [SimBa](https://arxiv.org/abs/2410.09754) architecture (Lee et al., 2025) combines normalised observations, residual blocks and layer normalisation. Its authors report that larger networks then improve sample efficiency, whereas larger networks had often made deep reinforcement learning less stable.

### A measurement

The laboratory trains a small ReLU network with Adam on 30 regression tasks in a row. The 256 inputs stay the same, and each task has new random targets and 150 steps. The loss is divided by the variance of the targets, so 1 means no better than predicting the mean.

Without intervention, the loss at the end of a task rises from $0.009$ for tasks 1 to 5 to $0.364$ for tasks 26 to 30. In the second hidden layer the fraction of dormant units rises from $0.14$ to $0.91$, and the effective rank falls from 70 to 8. With shrink and perturb before each task, the late loss is $0.006$, with 48 percent of the units dormant and an effective rank of 35. A full reset every ten tasks gives $0.039$.

This is the simplest setting in which the effect appears. Memorising random targets is harder than most regressions in reinforcement learning, and the numbers depend on the learning rate and the optimiser. The run shows that the rising loss, the dormant units and the loss of rank occur together, and that fresh parameters reverse them. It does not show which of them causes the others.

```python
def fresh_params(net, g):
    out = []
    for m in net:
        if isinstance(m, nn.Linear):
            w = torch.empty_like(m.weight); nn.init.kaiming_uniform_(w, generator=g)
            out += [w, torch.zeros_like(m.bias)]
    return out
def plasticity_run(method, tasks=30, steps=150, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(256, 16, generator=g)
    net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    with torch.no_grad():
        for p_, q in zip(net.parameters(), fresh_params(net, g)): p_.copy_(q)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    losses, dormant, ranks = [], [], []
    for t in range(tasks):
        y = torch.randn(256, 1, generator=g) * 3 + 2 * torch.randn(1, generator=g)   # new random targets each task
        if t > 0 and method == "shrink-perturb":                    # theta <- 0.8 theta + 0.2 theta_fresh
            with torch.no_grad():
                for p_, q in zip(net.parameters(), fresh_params(net, g)): p_.mul_(0.8).add_(0.2 * q)
        if t > 0 and method == "reset every 10" and t % 10 == 0:
            with torch.no_grad():
                for p_, q in zip(net.parameters(), fresh_params(net, g)): p_.copy_(q)
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(steps):
            loss = ((net(X) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            h = net[:4](X)                                            # second hidden layer
            score = h.abs().mean(0) / h.abs().mean().clamp_min(1e-12)
            dormant.append(float((score <= 0.025).float().mean()))    # dormant-unit score with tau = 0.025
            sv = torch.linalg.svdvals(h); q_sv = sv / sv.sum()
            ranks.append(float(torch.exp(-(q_sv * torch.log(q_sv + 1e-12)).sum())))   # effective rank
            losses.append(float(((net(X) - y) ** 2).mean() / y.var()))
    return np.array(losses), np.array(dormant), np.array(ranks)
for method in ("plain", "shrink-perturb", "reset every 10"):
    runs = [plasticity_run(method, seed=sd) for sd in range(3)]
    Lp = np.array([u[0] for u in runs]); Dp = np.array([u[1] for u in runs]); Rp = np.array([u[2] for u in runs])
    late = Lp[:, -5:].mean(1)
    print("%-15s normalised loss: tasks 1-5 %.3f, tasks 26-30 %.3f (seeds %s); dormant %.2f -> %.2f; effective rank %.0f -> %.0f"
          % (method, Lp[:, :5].mean(), late.mean(), np.round(late, 3), Dp[:, :5].mean(), Dp[:, -5:].mean(), Rp[:, :5].mean(), Rp[:, -5:].mean()))
```

### Practice: frames are not independent evidence

A policy trains on 100 simulator episodes of 200 frames each. How many examples is that? There are 20,000 frames, but neighbouring frames are almost identical, and all frames of an episode share its lighting, its object and its luck. If frames are split at random, nearly the same image can appear in training and in evaluation, and the evaluation score is too good. Split by episode to measure performance on new trajectories. Split by scene or environment to measure performance in new settings. When performance is the reward of an episode, the number to use for uncertainty is the number of independent episodes, and for a claim about a training method it is the number of independent training runs. Then change one source of shift at a time, such as lighting, camera position or dynamics, and check that the augmentation keeps the information needed to choose the action.

## World models

### Practising inside a prediction

A **world model** predicts what will happen after an action. A tennis player who sees the racket angle can imagine where the ball will go. An agent with such a model can try actions in imagination, at no cost in real interaction, and learn from the imagined results. Real experience then checks and improves the model.

The prediction does not have to be an image. It can be made in a learned representation, a short list of numbers called the **latent state**. Three uses are common. The agent can *train* its policy on imagined trajectories, as Dreamer does. It can *plan* at decision time by comparing imagined futures, as MuZero and TD-MPC2 do. Or it can use the model only to shape the representation, as in the self-prediction section above.

Why not imagine very far ahead? Errors compound, because each prediction starts from the previous prediction. If an error grows by a factor of $1.2$ per step, it is $1.2^{15}=15.4$ times larger after 15 steps and about $9{,}100$ times larger after 50. This is why imagined trajectories are short and why a value function summarises what comes after them.

### Two parts of the state in Dreamer

Dreamer keeps two pieces of internal state. The recurrent state $h_t$ is computed exactly from the previous latent states and actions. It carries what the past determines: where the ball was going. The stochastic latent $z_t$ carries what the past does not determine, such as which way the ball bounced on an uneven floor.

Two networks predict $z_t$. The **posterior** sees the current image as well as $h_t$. The **prior** sees only $h_t$. During training on real data both are available, and the model learns to make the prior agree with the posterior: it learns to predict what it would have understood from the image. During imagination there is no image, and the prior alone moves the state forward. Further outputs predict the reward, whether the episode continues, and in Dreamer also the image.

An imagined trajectory starts from a state inferred from recorded experience. The policy samples an action, the recurrent state advances, the prior supplies the next latent, and the model predicts the reward. This repeats for a few steps. The policy and the critic are trained on the results. What matters is whether the predicted rewards and the consequences of actions are right, and a decoded image that looks realistic does not establish that.

### The training objective, derived

We want the model to give high probability to the observed images and rewards. The difficulty is that the latent states were never observed. Start with one time step, one observation $o$ and one latent $z$, and leave out $h$ and the actions. The probability of $o$ adds over all possible latents:

```math
p(o)=\sum_zp(z)\thinspace p(o\mid z).
```

For a useful model, only a few latents explain a given image, and summing over all of them is hopeless. Let a distribution $q(z)$, which has seen the image, propose the plausible ones. Multiply and divide by it:

```math
p(o)=\sum_zq(z)\frac{p(z)\thinspace p(o\mid z)}{q(z)}=\mathbb E_{q}\Big[\frac{p(z)\thinspace p(o\mid z)}{q(z)}\Big].
```

Take the logarithm. The logarithm of an average is at least the average of the logarithms (Jensen's inequality, because the logarithm bends downward; for the numbers 1 and 4, $\log2.5=0.92$ and the average of the logarithms is $0.69$). Therefore

```math
\log p(o)\ \ge\ \mathbb E_q[\log p(o\mid z)]-\mathbb E_q\Big[\log\frac{q(z)}{p(z)}\Big]=\mathbb E_q[\log p(o\mid z)]-\mathrm{KL}(q\Vert p).
```

The first term asks the latent to explain the image. The second asks that the latent chosen after seeing the image be one that the prior would have predicted without it. The same steps, applied to a sequence of length $T$ in which $h_t$ is a known function of the past, give one such pair for each time step, with the reward added to what must be explained:

```math
\log p(o_{1:T},r_{1:T}\mid a_{1:T})\ \ge\ \sum_{t=1}^T\mathbb{E}_{q}\Big[\log p(o_t\mid h_t,z_t)+\log p(r_t\mid h_t,z_t)-\mathrm{KL}\big(q(z_t\mid h_t,o_t)\Vert p(z_t\mid h_t)\big)\Big].
```

*A small case.* Let there be two latents, "left" and "right". The prior says $(0.5,0.5)$. After seeing the image the posterior says $(0.9,0.1)$. The KL term is $0.9\log(0.9/0.5)+0.1\log(0.1/0.5)=0.529-0.161=0.368$ nats. If the recurrent state had learned that the ball was moving left and the prior said $(0.8,0.2)$, the term would be $0.9\log(0.9/0.8)+0.1\log(0.1/0.2)=0.106-0.069=0.037$. A better prediction of the future costs less.

### Why Dreamer cuts the KL term in two

The KL term can be reduced in two ways. The prior can move toward the posterior, which means learning the dynamics. The posterior can move toward the prior, which means describing the image only in ways that were predictable. A little of the second is useful. Too much and the latent stops describing the image.

DreamerV3 separates the two pulls. In one copy of the term the posterior is held constant and only the prior learns, with weight 1; in the other copy the prior is held constant and only the posterior learns, with weight $0.1$. (The first preprint used $0.5$ for the first weight.) Each copy is also replaced by 1 nat whenever it is smaller than 1. A constant has no gradient, so once the two distributions are that close the pressure stops, and the model spends its capacity on explaining the images. This device is called **free bits**. In the small case above, both $0.368$ and $0.037$ are below 1 and neither would produce a gradient; the real latent has many variables, and their KL terms are added before the comparison.

The latent is a list of 32 categorical variables with 32 classes each. A sample from a category is a jump, and a jump has no derivative. The **straight-through** estimator uses the sample in the forward direction and the derivative of the probabilities in the backward direction. Each categorical is also mixed with one percent of the uniform distribution, so no probability is ever zero and the KL term stays finite.

### Rewards of very different sizes: symlog and two-hot targets

[DreamerV3](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023) aimed at one set of hyperparameters for continuous control, Atari games, procedurally generated games and Minecraft. Rewards in these domains differ by orders of magnitude. With a squared error, a target of 1,000 predicted as 0 gives a gradient of size 2,000, and a target of $0.2$ gives $0.4$. No step size suits both.

The first device compresses large numbers and leaves small ones nearly unchanged:

```math
\mathrm{symlog}(x)=\mathrm{sign}(x)\log(1+|x|),\qquad \mathrm{symexp}(y)=\mathrm{sign}(y)(e^{|y|}-1).
```

Here $\mathrm{symlog}(0.2)=0.182$, $\mathrm{symlog}(1000)=6.91$ and $\mathrm{symlog}(-1000)=-6.91$. The second function undoes the first.

The second device turns regression into classification. Place a row of bin centres on the axis, let the network output a probability for each bin, and read out the average of the centres. The target for a number that lies between two centres is shared between them. With centres 0, 1 and 2 and a target of $1.3$, the weights are $0.7$ on 1 and $0.3$ on 2, because $0.7\times1+0.3\times2=1.3$. In general, for $b_k\le y< b_{k+1}$ the upper bin receives $w=(y-b_k)/(b_{k+1}-b_k)$ and the lower one $1-w$. This is a **two-hot** target. The loss is cross-entropy, and its derivative with respect to each logit is the predicted probability minus the target weight. That number always lies between $-1$ and 1, whatever the size of the return.

The laboratory encodes returns from $-3{,}000$ to $100{,}000$ and recovers each one up to rounding.

```python
symlog = lambda x: np.sign(x) * np.log1p(np.abs(x))
symexp = lambda y: np.sign(y) * np.expm1(np.abs(y))
bins = np.linspace(-20, 20, 255)
def two_hot(y):
    k = np.clip(np.searchsorted(bins, y) - 1, 0, len(bins) - 2)
    w = (y - bins[k]) / (bins[k + 1] - bins[k])
    out = np.zeros(len(bins)); out[k] = 1 - w; out[k + 1] = w
    return out
for ret in (-3000.0, -1.5, 0.0, 0.2, 47.0, 1e5):
    y = symlog(ret); enc = two_hot(y)
    assert abs(symexp(enc @ bins) - ret) < 1e-6 * max(1, abs(ret)) and abs(enc.sum() - 1) < 1e-12
print("symlog/two-hot round trip exact for returns from -3e3 to 1e5")
```

The round trip is exact for a single number and needs care for a random one. If the return is 0 or 1,000 with equal chance, its mean is 500. The average of the two symlogs is $3.45$, and symexp of that is only $30.6$. Averaging has to happen in the original units. The first version of the paper averaged on the compressed scale. The later version places the bin centres themselves at $\mathrm{symexp}$ of equally spaced numbers and averages those, so the average is taken in the original units.

The actor needs one more adjustment. Its objective adds an entropy bonus of fixed size to returns of unknown size. DreamerV3 divides the returns by the running distance between their 5th and 95th percentiles, but never by less than 1. Large returns are scaled down, and small returns that may be only noise are not scaled up.

### Learning from imagined steps: the λ-return

An imagined trajectory of $H$ steps supplies rewards and values. Bootstrapping after one step trusts the critic. Using all imagined rewards trusts the model. The **λ-return** mixes the two, and is computed backward from the end:

```math
R_t^\lambda=r_t+\gamma c_t\left((1-\lambda)v(s_{t+1})+\lambda R_{t+1}^\lambda\right),\qquad R_H^\lambda=v(s_H),
```

where $v$ is the critic and $c_t$ is the predicted probability that the episode continues.

*By hand.* Take $H=2$, rewards 0 and 1, critic values $v(s_1)=0.5$ and $v(s_2)=0.4$, $\gamma=0.9$, $\lambda=0.95$ and $c_t=1$. The last step gives $R_1=1+0.9\times0.4=1.36$. The first gives $R_0=0+0.9\times(0.05\times0.5+0.95\times1.36)=1.185$. Compare the $n$-step returns. One step gives $0.9\times0.5=0.45$. Two steps give $0.9\times1+0.81\times0.4=1.224$. The mixture $0.05\times0.45+0.95\times1.224$ is also $1.185$. In general the recursion gives weight $(1-\lambda)\lambda^{n-1}$ to the $n$-step return and all remaining weight to the longest one. The laboratory checks this on random numbers. A value of $\lambda$ near 1 relies on the model's rewards over the whole horizon, and $\lambda=0$ relies on the critic after one step.

DreamerV3 imagines about 15 steps. Its published version ([Nature, 2025](https://www.nature.com/articles/s41586-025-08744-2)) reports results on more than 150 tasks with a single configuration. Its authors also report the first agent to collect diamonds in Minecraft from scratch, without human data or a curriculum.

### Model exploitation

A policy trained inside a model looks for the best predicted outcome. If the model is wrong somewhere, and wrong in the optimistic direction, the policy goes there. This is **model exploitation**. It is a consequence of optimisation, and a more powerful optimiser makes it worse.

The simulation lemma of Chapter 27 bounds the error in value when the model is slightly wrong everywhere. A learned model is not like that. It is accurate where there are data and can be very wrong elsewhere. The laboratory reduces the problem to one number. The true reward of action $a$ is $-a^2$, so the best action is 0. Sixty noisy samples are taken with most actions between $-1.2$ and $1.2$. A polynomial of degree 5 is fitted, and then the best action between $-3$ and 3 is chosen according to the fit.

The fit chooses $a=+3.00$. It predicts a reward of $+7.44$ there, and the true reward is $-9.00$. Averaging 20 fits on resampled data does not help: the average chooses the same action and predicts $+9.07$, because all of them are unconstrained outside the data and most err in the same direction. What helps is their disagreement. Choosing the action with the best *average minus one standard deviation* gives $a=0.00$, the true optimum. Far from the data the 20 fits differ by large amounts, and the penalty removes the attraction.

```python
wm = np.random.default_rng(1525)
T_im, gam_im, lam_im = 12, 0.97, 0.95
r_im, v_im, cont = wm.normal(size=T_im), wm.normal(size=T_im + 1), (wm.random(T_im) > 0.1).astype(float)
def lambda_returns(r, v, c, gam, lam):
    out = np.zeros(len(r)); nxt = v[-1]
    for t in reversed(range(len(r))):
        nxt = r[t] + gam * c[t] * ((1 - lam) * v[t + 1] + lam * nxt); out[t] = nxt
    return out
def nstep(t, n):                                               # n-step return with continuation flags
    g, disc = 0.0, 1.0
    for k in range(t, t + n): g += disc * r_im[k]; disc *= gam_im * cont[k]
    return g + disc * v_im[t + n]
direct = np.array([sum((1 - lam_im) * lam_im ** (n - 1) * nstep(t, n) for n in range(1, T_im - t))
                   + lam_im ** (T_im - t - 1) * nstep(t, T_im - t) for t in range(T_im)])
assert np.allclose(lambda_returns(r_im, v_im, cont, gam_im, lam_im), direct)
print("recursive lambda-return equals the mixture of n-step returns (max diff %.1e)"
      % np.abs(lambda_returns(r_im, v_im, cont, gam_im, lam_im) - direct).max())
true_r = lambda a: -a ** 2                                      # the best action is 0
a_data = wm.normal(0, 0.6, 60); r_data = true_r(a_data) + wm.normal(0, 0.3, 60)
a_grid = np.linspace(-3, 3, 601)
fit5 = lambda a, y: np.polyfit(a, y, 5)
single = np.polyval(fit5(a_data, r_data), a_grid)
ens = np.array([np.polyval(fit5(a_data[i], r_data[i]), a_grid) for i in (wm.integers(0, 60, 60) for _ in range(20))])
for name, pred, score in (("single model", single, single), ("ensemble mean", ens.mean(0), ens.mean(0)),
                          ("mean - 1 sd (pessimistic)", ens.mean(0), ens.mean(0) - ens.std(0))):
    i = int(np.argmax(score))
    print("%-26s picks a=%+.2f: model predicts %+.2f, true reward %+.2f" % (name, a_grid[i], pred[i], true_r(a_grid[i])))
```

This is the principle of several methods. [MOPO](https://arxiv.org/abs/2005.13239) (Yu et al., 2020) learns from a fixed dataset and subtracts a multiple of an uncertainty estimate from the model's reward. [MBPO](https://arxiv.org/abs/1906.08253) starts very short imagined trajectories from real states. Dreamer keeps its horizon short and keeps collecting real data with the current policy, so places where the model is too optimistic are visited and corrected. The size of the penalty is a choice: with none the policy exploits the model, and with too much it never leaves the data. An ensemble can also agree and be wrong, so disagreement is a useful signal and not a guarantee.

### Models that do not draw images

Reconstructing the image gives a strong training signal but spends effort on details that do not matter. Several methods drop it.

**TD-MPC2** ([Hansen, Su and Wang, 2024](https://arxiv.org/abs/2310.16828)) trains its latent model to predict its own next latent state, the reward and the value. It then plans at every step. It samples many short action sequences, runs each through the model, adds the critic's value at the end, and averages the sequences with weights proportional to $e^{\mathrm{return}/\tau}$. *By hand:* three candidate plans have returns 1, 2 and 3 and first actions $-1$, 0 and $+1$. With $\tau=1$ the weights are $0.090$, $0.245$ and $0.665$, and the averaged first action is $0.575$. The agent executes the first action, observes, and plans again. This scheme is model predictive control; the weighted averaging is called MPPI. A single TD-MPC2 agent was trained on dozens of continuous-control tasks.

**MuZero** (Chapter 30) trains a model only to predict rewards, values and the policy, and searches a tree with it. **EfficientZero** ([Ye et al., 2021](https://arxiv.org/abs/2111.00210)) added a self-prediction loss and other changes for Atari 100k.

Others move toward more detail. **IRIS** ([Micheli et al., 2023](https://arxiv.org/abs/2209.00588)) turns each frame into a few discrete tokens and predicts them with a transformer, as a language model predicts words. **DIAMOND** ([Alonso et al., 2024](https://arxiv.org/abs/2405.12399)) predicts the next frame with a diffusion model in pixel space. Its authors argue that discrete codes can drop small details that matter, such as a tiny enemy on the screen. They report a mean human-normalised score of $1.46$ on Atari 100k for an agent trained entirely inside the model. That scale puts random play at 0 and a human tester at 1.

Large generative video models are now studied as interactive simulators (Chapter 157). The evaluation question is the same and harder: are the imagined consequences right in the places the policy goes? Video-quality scores do not measure that. A direct test takes real recorded action sequences, runs them in the model from the same starting frames, and compares the predicted rewards and object positions with what happened. A second test ranks several policies in the model and on the real system and checks whether the order agrees.

World models help when the dynamics can be learned from modest data and the imagined steps stay accurate over the horizon that matters. They help less when the simulator is already cheap, because then the real thing costs no more than the imagined one.

## Exploration when almost every image is new

### Why random actions are not enough

The simplest exploration adds randomness to the current policy: an occasional random action, a little noise on the motor command, or an entropy bonus that keeps the policy from becoming certain. This visits states near the ones already visited. It fails when the reward needs a long specific sequence. Suppose a door opens only after ten correct left-or-right choices in a row. Random choices succeed with probability $(1/2)^{10}=1/1024$. For twenty choices it is about one in a million.

Directed methods give the agent an **intrinsic reward**, an extra reward for reaching something new. The remaining question is what "new" means for an image. A slightly different shadow makes every image new at the level of pixels.

### Counting, when states can be counted

If the states can be listed, count the visits. Let a reward between 0 and 1 have been observed $N$ times, with average $\hat r$. Hoeffding's inequality (Chapter 3) says that with probability at least $1-\delta$ the true mean $r$ satisfies

```math
|\hat r-r|\le\sqrt{\frac{\log(2/\delta)}{2N}} .
```

With $\delta=0.05$ and $N=100$ the limit is $0.136$, and with $N=400$ it is $0.068$. The uncertainty falls like $1/\sqrt N$. Adding $\beta/\sqrt N$ to the reward therefore evaluates each state near the top of what it could plausibly be worth. Either the state is as good as hoped, or the visit shows that it is not. This is **optimism in the face of uncertainty**, and [Strehl and Littman (2008)](https://doi.org/10.1016/j.jcss.2007.08.009) proved that such a bonus, called MBIE-EB, needs only a polynomial number of steps when states are finite. For images the count of nearly every state is zero, and three replacements are used.

### Replacement 1: a count from a probability model

Train a model that assigns a probability to every image. An image like many earlier ones gets a high probability. How can this be turned into a count? Bellemare et al. ([2016](https://arxiv.org/abs/1606.01868)) looked at how much the probability rises when the model is trained on the image once more. A probability that rises a lot belongs to a new image.

Take a model that only records frequencies. After $n=10$ observations, an image seen $N=2$ times has probability $\rho=2/10=0.2$. After one more observation of it the probability is $\rho'=3/11=0.273$. For a general model we know only $\rho$ and $\rho'$, and ask which count $\hat N$ and total $\hat n$ would explain them:

```math
\rho=\frac{\hat N}{\hat n},\qquad \rho'=\frac{\hat N+1}{\hat n+1}.
```

The first equation gives $\hat N=\rho\hat n$. Put this in the second and multiply out: $`\rho'\hat n+\rho'=\rho\hat n+1`$. Collect the terms with $\hat n$: $`\hat n(\rho'-\rho)=1-\rho'`$. Hence

```math
\hat n=\frac{1-\rho'}{\rho'-\rho},\qquad \hat N=\rho\hat n=\frac{\rho(1-\rho')}{\rho'-\rho}.
```

In the example $\hat N=0.2\times0.727/0.0727=2$, the true count. The formula needs $`\rho'>\rho`$: training on an image must make it more likely. The bonus is $\beta/\sqrt{\hat N+0.01}$.

The quality of this **pseudo-count** is the quality of the model's idea of similarity. Two images that differ only in a moving curtain should share a count, and a model of pixels does not ensure that.

### Replacement 2: the error of a prediction

What the agent cannot predict, it has not learned. **Curiosity** rewards the error of a learned prediction of the next state. The **intrinsic curiosity module** ([Pathak et al., 2017](https://arxiv.org/abs/1705.05363)) makes the prediction in a special representation, trained to answer the question "which action was taken between these two images?". Such features keep what the agent can influence, such as its own arm, and can ignore leaves moving in the wind.

Prediction error has a famous weakness. Put a television that shows random pictures in the maze. Its next picture can never be predicted, so the reward never fades, and the agent sits down and watches. This is the **noisy-TV problem**. In numbers: for a fair coin shown as 0 or 1, the best prediction is $0.5$ and its average squared error stays at $0.25$ forever. The error mixes two things, what has not been learned yet and what cannot be learned.

**Random network distillation**, RND ([Burda et al., 2019](https://arxiv.org/abs/1810.12894)), removes the second. A fixed network with random weights turns the current observation into a list of numbers. A second network is trained to give the same numbers on the observations visited so far. The answer it must learn is a fixed function of the observation, so there is no randomness in it, and with enough visits the error can go to zero. On an observation unlike the earlier ones the error is large. The novelty reward is this squared error. The television is only partly cured: if it shows a truly new picture each time, each picture is a new observation, and its error stays high until the second network generalises over such pictures.

RND made large progress on Montezuma's Revenge, a game in which the first reward needs a long exact sequence of moves. Several details were needed. Observations are normalised before they enter the random network, since a fixed random network cannot adapt to their scale. The bonus is divided by a running estimate of the standard deviation of its return, because it shrinks as the agent learns. Task rewards and novelty rewards have separate value estimates and discounts, and the novelty return continues past the end of a game, because losing a life does not make a known room new again.

The laboratory trains RND on 64 states, some visited often and some never. The rank correlation between bonus and visit count is $-0.972$: ordering the states by bonus gives almost the reverse of the order by visits. The most visited state has a bonus near zero, and the states never visited have the largest.

```python
torch.manual_seed(7); r = np.random.default_rng(7)
S = 64
states = torch.eye(S) + 0.05 * torch.randn(S, S)                       # one image-like code per state
visit_p = 0.85 ** np.arange(S); visit_p /= visit_p.sum()               # a few states are visited often
target = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, 16))
for prm in target.parameters(): prm.requires_grad_(False)               # fixed random network
pred = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, 16))
opt = torch.optim.Adam(pred.parameters(), lr=1e-3)
visits = np.zeros(S)
for _ in range(1500):
    idx = r.choice(S, 64, p=visit_p); np.add.at(visits, idx, 1)
    x = states[idx]
    loss = (pred(x) - target(x)).pow(2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad(): err = (pred(states) - target(states)).pow(2).sum(1).numpy()
rank = lambda a: np.argsort(np.argsort(a))
spearman = np.corrcoef(rank(err), rank(visits))[0, 1]
print("RND bonus vs visit count: Spearman %.3f; bonus for most-visited %.4f, never-visited %.3f"
      % (spearman, err[np.argmax(visits)], err[visits == 0].mean() if (visits == 0).any() else float('nan')))
assert spearman < -0.8
```

### What the RND error measures

In a linear model the RND error can be computed exactly. Describe each state by features $\phi$, a column of $d$ numbers. Let the fixed random target be $`y(x)=\phi(x)^\top w^*`$, with each entry of $`w^*`$ drawn from a normal distribution with mean 0 and variance 1. Fit $\hat w$ to the visited states by ridge regression with penalty $\lambda$ (Chapter 7). With the visited features as the rows of $\Phi$, and $A=\Phi^\top\Phi+\lambda I$, the solution is $`\hat w=A^{-1}\Phi^\top\Phi w^*`$. Since $\Phi^\top\Phi=A-\lambda I$, this is $`\hat w=w^*-\lambda A^{-1}w^*`$. The prediction error at a state with features $\phi$ is then $`-\lambda\phi^\top A^{-1}w^*`$. The square of a fixed vector times a vector of independent unit normals has average equal to the squared length of the fixed vector, so

```math
\mathbb{E}\left[\left(\phi^\top(\hat w-w^*)\right)^2\right]=\lambda^2\thinspace\phi^\top A^{-2}\phi .
```

*First case: states share nothing.* Give each state its own feature, 1 for itself and 0 elsewhere. Then $A$ is diagonal with entries $N+\lambda$, and the error is $\lambda^2/(N+\lambda)^2$. With $\lambda=1$ and $N=9$ the squared error is $0.01$. The count bonus would be $1/\sqrt9=0.33$. The raw RND reward falls like $1/N^2$ and even its square root falls like $1/N$, both faster than $1/\sqrt N$. RND therefore orders states as a count would and does not have the size of a count bonus.

*Second case: states share features.* The matrix $A$ adds up what all visited states taught about each direction, so the error at a state depends on whether similar states were visited. The laboratory visits eight states with overlapping features between 1 and 207 times. The rank correlation of the error with the visit count is only $-0.643$: a state visited once has a smaller error than states visited 14 and 24 times, because other states cover its features. The rank correlation with $\lambda\phi^\top A^{-1}\phi$, the uncertainty that Bayesian linear regression assigns to the state, is $0.929$. This is the behaviour we want when the features capture what matters, and it is the source of failure when they do not.

The same block checks the pseudo-count formula. A frequency model returns the exact counts. A smoothed model that starts every count at one half returns $N+\tfrac12$.

```python
pc = np.random.default_rng(1526)
K_pc = 8
obs_pc = pc.choice(K_pc, size=500, p=np.r_[0.4, 0.25, 0.15, 0.1, 0.05, 0.03, 0.019, 0.001])
counts_pc = np.bincount(obs_pc, minlength=K_pc).astype(float); n_pc = counts_pc.sum()
pseudo = lambda rho, rho_new: rho * (1 - rho_new) / (rho_new - rho)
emp = pseudo(counts_pc / n_pc, (counts_pc + 1) / (n_pc + 1))                       # empirical model
kt = pseudo((counts_pc + 0.5) / (n_pc + K_pc / 2), (counts_pc + 1.5) / (n_pc + 1 + K_pc / 2))   # Krichevsky-Trofimov
print("counts        ", counts_pc.astype(int)); print("empirical N^  ", np.round(emp, 2)); print("KT-smoothed N^", np.round(kt, 2))
assert np.allclose(emp, counts_pc) and np.allclose(kt, counts_pc + 0.5)
lam_r, d_r = 1.0, 5
feat = pc.normal(size=(K_pc, d_r)); feat /= np.linalg.norm(feat, axis=1, keepdims=True)
Phi_r = feat[obs_pc]                                                               # one row per visit
A_r = Phi_r.T @ Phi_r + lam_r * np.eye(d_r)
W_star = pc.normal(size=(20_000, d_r))                                             # many random target networks
W_hat = np.linalg.solve(A_r, Phi_r.T @ Phi_r @ W_star.T).T
mc_err = np.mean(((W_hat - W_star) @ feat.T) ** 2, 0)
theory = lam_r ** 2 * np.einsum('sd,de,se->s', feat, np.linalg.matrix_power(np.linalg.inv(A_r), 2), feat)
post_var = lam_r * np.einsum('sd,de,se->s', feat, np.linalg.inv(A_r), feat)
print("RND error (MC)     ", np.round(mc_err, 5)); print("lam^2 phi'A^-2 phi ", np.round(theory, 5))
assert np.allclose(mc_err, theory, rtol=0.05)
rk = lambda a: np.argsort(np.argsort(a))
print("rank correlation of RND error with posterior variance %.3f, with visit count %.3f"
      % (np.corrcoef(rk(mc_err), rk(post_var))[0, 1], np.corrcoef(rk(mc_err), rk(counts_pc))[0, 1]))
```

### Replacement 3: act on one plausible belief at a time

Train several value networks, each on a different random sample of the data and from a different random start. Where data are plentiful they agree, and elsewhere they do not. At the start of each episode choose one at random and follow it to the end. This is **Bootstrapped DQN** ([Osband et al., 2016](https://arxiv.org/abs/1602.04621)), an approximation to Thompson sampling (Chapter 31). A network that happens to believe the door is worth reaching will try the entire sequence. Per-step randomness changes its mind at every step and rarely completes anything.

**Go-Explore** ([Ecoffet et al., 2021](https://www.nature.com/articles/s41586-020-03157-9)) separates remembering from exploring. It keeps an archive of places reached, grouped by strongly reduced images. It goes back to a promising place, by restoring the simulator or with a policy trained to reach it, and explores from there. It solved Atari games that had resisted other methods. The price is a hand-chosen grouping of images, and in one version the ability to reset the simulator, which a real robot does not have.

### Combining the two rewards

The total reward is the task reward plus a coefficient times the novelty reward. The novelty reward changes as the agent learns, so the coefficient has to be judged on a normalised scale. Too small, and the door is never found. Too large, and the agent keeps exploring after the task could be solved. The final policy should be evaluated on the task reward alone.

For a language or vision–language model, exploration looks different. The policy proposes several answers to the same question, and it can only learn from the kinds of answer it proposes. If training makes it sample nearly the same answer every time, discovery stops. This is **entropy collapse**, and the section on training with verifiable rewards measures it.

## Learning the whole distribution of returns

### Why the mean can hide what matters

A risky action pays 10 with probability $0.3$ and 0 otherwise. Its value is 3, a return that never occurs. A **distributional** method learns the probabilities of the possible returns. Chapter 28 introduces C51, which uses fixed bins. This section explains the theory behind it and an alternative based on quantiles.

Let $Z(s,a)$ be the return as a random quantity. The Bellman equation keeps its form, but now says that two random quantities have the same distribution: $Z(s,a)$ is distributed like $R+\gamma Z(S',A')$, with the next state and action also random. In words, take the distribution of the next return, squeeze it toward zero by $\gamma$, shift it by the reward, and mix over the possible next states.

### Which distance shrinks

Repeating the ordinary Bellman update converges because each application shrinks errors by $\gamma$. Does the same hold for distributions? The answer depends on how their distance is measured.

For distributions on a line, the Wasserstein distance is easy to compute: sort both samples and pair them in order. The samples 0, 2 and 1, 5 give pairs $(0,1)$ and $(2,5)$ and an average distance of $(1+3)/2=2$. Now apply the update to both with the same reward 7 and $\gamma=0.9$. They become 7, 8.8 and 7.9, 11.5, with distance $(0.9+2.7)/2=1.8$. The shift cancelled, and the squeeze multiplied the distance by $0.9$.

The general proof uses the same two facts. Pair the two next returns $X_1$ and $X_2$ in the best way and use the same reward for both. Then $|(R+\gamma X_1)-(R+\gamma X_2)|=\gamma|X_1-X_2|$. Mixing over next states with the same probabilities cannot do worse than the mixture of the pairings. So the largest distance over all state–action pairs shrinks by $\gamma$ in each application, which is the result of [Bellemare, Dabney and Munos (2017)](https://arxiv.org/abs/1707.06887).

Other distances do not behave this way. Take a return that is surely 0 and one that is surely 1. Their *total variation* distance, half the sum of the absolute differences of the probabilities, is 1, the largest possible. After the update they are at 7 and $7.9$, still in different places, and the distance is still 1. The KL divergence between them is infinite before and after. When the next action is chosen greedily, the update is not a contraction in the Wasserstein distance either. The means still converge as in Q-learning, and the distributions need not.

### Learning quantiles

**QR-DQN** ([Dabney et al., 2018](https://arxiv.org/abs/1710.10044)) describes a distribution by $N$ numbers, each standing for a share $1/N$ of the probability. Which numbers are best? With $N=2$, one number stands for the lower half and one for the upper half. To minimise the average absolute distance within a half, choose its median. The medians of the two halves are the quantiles at levels $0.25$ and $0.75$. For general $N$ the levels are $\hat\tau_i=(2i-1)/(2N)$.

A quantile can be learned from samples by a loss that charges the two kinds of error differently. For level $\tau$, prediction $\theta$ and sample $z$, the **pinball loss** is $\tau(z-\theta)$ when the sample is above the prediction and $(1-\tau)(\theta-z)$ when it is below. At $\tau=0.9$, being one unit too low costs $0.9$ and being one unit too high costs $0.1$, so the prediction is pushed up until few samples lie above it. How far exactly? Gradient descent raises $\theta$ by $\alpha\tau$ whenever a sample is above and lowers it by $\alpha(1-\tau)$ whenever a sample is below. Let $F$ be the probability of a sample below. The pushes balance when $\tau(1-F)=(1-\tau)F$, which simplifies to $F=\tau$. The prediction rests where a fraction $\tau$ of the samples lies below it, which is the definition of the quantile. Both cases together are the update

```math
\theta_i\leftarrow\theta_i+\alpha\big(\hat\tau_i-\mathbb{1}[z< \theta_i]\big),\qquad z=r+\gamma\theta_j(s'),
```

where $\mathbb 1[\cdot]$ is 1 if the statement holds and 0 otherwise, and $\theta_j(s')$ is a randomly chosen quantile of the next state. Dabney et al. show that the update combined with the projection onto $N$ numbers is still a $\gamma$-contraction, in the version of the Wasserstein distance that takes the largest gap over all levels. Deep implementations smooth the corner of the loss at zero (the quantile Huber loss).

**IQN** ([Dabney et al., 2018](https://arxiv.org/abs/1806.06923)) gives the level $\tau$ to the network as an input and so learns every quantile. This makes cautious behaviour possible. The average of the lowest 10 percent of the returns is the **conditional value at risk** at level $0.1$, and an agent can choose the action with the best such average.

### What the laboratory shows

The laboratory learns 32 quantiles in a chain of three states whose middle state pays 10 with probability $0.3$ and 0 otherwise. After 150,000 updates the learned quantiles are at a Wasserstein distance of $0.31$ and $0.28$ from the true ones in the first two states, on a range of about 11, and $0.006$ in the last. The 10th and 90th percentiles are right to about $0.1$.

The means are not right, and there is a reason. Quantiles do not preserve the mean. For the risky action above, two quantiles at levels $0.25$ and $0.75$ are 0 and 10, whose average is 5 and not 3. With 32 quantiles the effect is smaller and still present: for the middle state the exact quantiles average $3.996$ and the true mean is $3.903$. The learned ones average $3.723$, because the projection error enters again at each bootstrap and because the learning has a finite number of samples. The projection of C51 onto bins, by contrast, preserves the mean as long as the returns stay inside the range of the bins.

The second part applies the exact distributional update to two different starting distributions. The largest distance shrinks by exactly $0.9$ in each step, so the bound is reached.

```python
dr = np.random.default_rng(1523)
gam_d, Nq = 0.9, 32
def reward_d(s, n):                                            # state 1 is risky: 10 with probability 0.3, else 0
    if s == 1: return np.where(dr.random(n) < 0.3, 10.0, 0.0)
    return dr.normal(1.0, 0.5, n)
def mc_returns(s, n=400_000):
    g, disc = np.zeros(n), 1.0
    for k in range(s, 3): g += disc * reward_d(k, n); disc *= gam_d
    return g
tau_hat = (2 * np.arange(Nq) + 1) / (2 * Nq)                   # quantile midpoints, the W1-optimal levels
theta_q = np.zeros((3, Nq))
for it in range(150_000):                                      # sample-based quantile TD, tabular
    lr_q = 0.1 / (1 + it / 2000)
    s = int(dr.integers(3))
    target = reward_d(s, 1)[0] + (gam_d * theta_q[s + 1][dr.integers(Nq)] if s < 2 else 0.0)
    theta_q[s] += lr_q * (tau_hat - (target < theta_q[s]))     # gradient step on the pinball loss
for s in range(3):
    g = mc_returns(s); q_true = np.quantile(g, tau_hat)
    print("state %d: W1(learned, true quantiles) %.3f; mean: learned %.3f, true midpoint quantiles %.3f, E[G] %.3f; 10%%/90%%: learned %.2f/%.2f, true %.2f/%.2f"
          % (s, np.mean(np.abs(np.sort(theta_q[s]) - q_true)), theta_q[s].mean(), q_true.mean(), g.mean(),
             np.quantile(theta_q[s], 0.1), np.quantile(theta_q[s], 0.9), np.quantile(g, 0.1), np.quantile(g, 0.9)))
def w1_exact(xa, wa, xb, wb):                                  # W1 = integral of |F_a - F_b| for weighted atoms
    xs = np.concatenate([xa, xb]); w = np.concatenate([wa, -wb]); o = np.argsort(xs)
    Fd = np.cumsum(w[o]); return np.sum(np.abs(Fd[:-1]) * np.diff(xs[o]))
r_atoms = [(np.array([0.5, 1.5]), np.array([0.5, 0.5])), (np.array([0.0, 10.0]), np.array([0.7, 0.3])),
           (np.array([0.5, 1.5]), np.array([0.5, 0.5]))]
def T_dist(Z):                                                 # exact distributional Bellman operator on atoms
    out = []
    for s in range(3):
        xa, wa = Z[s + 1] if s < 2 else (np.zeros(1), np.ones(1))
        ra, rw = r_atoms[s]
        out.append(((ra[:, None] + gam_d * xa[None, :]).ravel(), (rw[:, None] * wa[None, :]).ravel()))
    return out + [(np.zeros(1), np.ones(1))]
Za = [(dr.normal(0, 1, 16), np.full(16, 1 / 16)) for _ in range(3)] + [(np.zeros(1), np.ones(1))]
Zb = [(dr.exponential(5, 16), np.full(16, 1 / 16)) for _ in range(3)] + [(np.zeros(1), np.ones(1))]
for step in range(2):
    before = max(w1_exact(*Za[s], *Zb[s]) for s in range(3))
    Za, Zb = T_dist(Za), T_dist(Zb)
    after = max(w1_exact(*Za[s], *Zb[s]) for s in range(3))
    print("step %d: sup-W1 %.4f -> %.4f, ratio %.4f (gamma %.1f)" % (step, before, after, after / before, gam_d))
    assert after <= gam_d * before + 1e-12
```

### Why it helps when only the mean is used

Most agents act on the mean of the learned distribution. In an exact table this gives the same policy as learning the mean directly. The gains seen with neural networks must therefore come from learning. Predicting a distribution gives the shared layers a richer signal, and cross-entropy gives gradients whose size does not depend on the size of the returns.

[Farebrother et al. (2024)](https://arxiv.org/abs/2403.03950) tested the second idea by itself. They trained value networks to classify the return into bins, with the target spread over neighbouring bins by a Gaussian (**HL-Gauss**), and found that this scaled better than squared error in several domains. The two-hot targets of DreamerV3 belong to the same family.

The distribution itself is needed in three cases: when the objective is cautious, as for a robot near people; when exploration uses the spread of the returns; and when a researcher wants to understand a critic. A prediction with two peaks explains a mean that matches no outcome.

## Keeping policy updates stable

Training by reinforcement learning breaks for reasons that can be named. The data change when the policy changes. The targets of the critic move with the critic. Rewards and advantages change scale. One large update can ruin the policy that must collect the next data. Networks lose the ability to learn. Each reason has a measurement that shows it, and this section collects both the remedies and the measurements.

### What the PPO clip does and does not do

PPO collects a batch of experience, then makes several gradient steps on it. After the first step the policy is no longer the one that collected the batch. The ratio $r=\pi_\theta(a\mid s)/\pi_{\mathrm{old}}(a\mid s)$ corrects for this, and the clipped objective $`\min(r\hat A,\ \mathrm{clip}(r,1-\epsilon,1+\epsilon)\hat A)`$ stops rewarding further change once the ratio has left the interval.

Take $\epsilon=0.2$ and an action with $\hat A=+2$. At $r=1.1$ the objective is $2.2$ and it still increases with $r$. At $r=1.5$ it is $\min(3.0,2.4)=2.4$, and it stays $2.4$ for any larger $r$, so its gradient is zero. For a harmful action with $\hat A=-2$ and $r=1.5$, the objective is $\min(-3.0,-2.4)=-3.0$. It is not clipped, and the gradient still pushes the probability down. This is why the minimum is there: it removes the incentive to go too far, and it keeps the correction of a move in the wrong direction.

The clip is not a wall. A sample whose gradient is zero can still have its ratio changed, because the network's weights are shared and other samples keep moving them. It also says nothing about states outside the batch. So implementations also watch the KL divergence, and stop the epochs on the current batch when it becomes too large.

### Implementation details that change results

[Engstrom et al. (2020)](https://arxiv.org/abs/2005.12729) removed PPO's small code-level choices one at a time. Much of the reported advantage over an earlier method, TRPO, came from these choices and not from the clip. [Andrychowicz et al. (2021)](https://arxiv.org/abs/2006.05990) trained a very large number of agents to see which choices matter. Normalising observations and a small initial action scale helped, and clipping the value loss did not reliably help. [Huang et al. (2022)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) list 37 details of the reference implementation. The ones to know by heart follow, with the reason for each.

**Normalise the advantages** in each minibatch: subtract the mean and divide by the standard deviation. Then the learning rate means the same thing for rewards of size $0.01$ and of size 100. **Normalise observations** by running statistics, since one input in thousands and another in thousandths make optimisation slow. **Scale rewards** by a running estimate of the standard deviation of the return. **Limit the length of the gradient**, so that one strange batch cannot take a giant step. **Lower the learning rate** over training. **Add a small entropy bonus** so that the policy does not become certain too early.

**Treat time limits correctly.** If a robot falls, the episode has ended and the future return is 0. If the simulator merely stopped after 1,000 steps, the future was cut off and not lost, so the target must include $\gamma V(s')$. Suppose the reward is 1 per step forever and $\gamma=0.99$. The true value is $1/(1-0.99)=100$. Treating the time limit as an end teaches the critic that the last state is worth 1, and nothing in the image tells it why.

Running statistics must be computed without storing the whole stream. Suppose we have seen $n$ numbers with mean $m$, and a new chunk of $n_b$ numbers has mean $m_b$. The new mean is $m+(m_b-m)\thinspace n_b/(n+n_b)$. For the variance, keep the sum of squared deviations $M$. After joining two groups, the deviations are those inside each group plus those caused by the two means being different:

```math
M_{\mathrm{new}}=M+M_b+(m_b-m)^2\frac{n\thinspace n_b}{n+n_b} .
```

Check it with a first group 1, 3 and a second group with the single number 8. The first group has $m=2$, $M=2$. The second has $m_b=8$, $M_b=0$. The new mean is $2+6\cdot\tfrac13=4$. The new sum is $2+0+36\cdot\tfrac23=26$. Directly, $(1-4)^2+(3-4)^2+(8-4)^2=9+1+16=26$. The laboratory feeds a stream in 37 chunks and recovers the statistics of the whole.

```python
class RunningMeanStd:
    def __init__(self): self.n, self.mean, self.m2 = 0, 0.0, 0.0
    def update(self, x):
        nb, mb, vb = len(x), x.mean(), x.var()
        d = mb - self.mean; n = self.n + nb
        self.mean += d * nb / n
        self.m2 += vb * nb + d ** 2 * self.n * nb / n
        self.n = n
    @property
    def var(self): return self.m2 / self.n
r = np.random.default_rng(5); stream = r.normal(3, 7, 10_000)
rms = RunningMeanStd()
for chunk in np.array_split(stream, 37): rms.update(chunk)
assert abs(rms.mean - stream.mean()) < 1e-9 and abs(rms.var - stream.var()) < 1e-6
print("running mean/var match batch statistics: %.4f %.4f" % (rms.mean, rms.var))
```

### What to log, and how to read it

The average return says that something is wrong and not what. Six more curves tell more.

The **KL divergence** between the policies before and after an update measures how far the policy moved. The **clip fraction** is the share of samples whose ratio left the interval. When both rise together, updates are too large: lower the learning rate or use fewer epochs. The **entropy** of the policy should fall slowly. A quick fall in the first part of training means that the policy has stopped trying alternatives.

The **explained variance** of the critic is $1-\mathrm{Var}(G-V)/\mathrm{Var}(G)$, with $G$ the observed returns and $V$ the predictions. For returns $0,10$ and predictions $2,8$, the errors are $-2$ and $2$ with variance 4, the returns have variance 25, and the result is $1-4/25=0.84$. A critic that predicts a constant gets 0, and a critic with a negative value is worse than a constant. The **gradient norm** shows sudden spikes. The **distribution of returns** shows whether an average of 50 means that all episodes reach 50 or that half reach 100 and half reach 0.

### Estimating the KL divergence from samples

For a language model the KL divergence cannot be summed over all possible answers, so it is estimated from sampled ones. Let samples come from $q$, and let $r=p(x)/q(x)$. The goal is $`\mathrm{KL}(q\Vert p)=\mathbb{E}_q[-\log r]`$. Three estimators are common ([Schulman, 2020](http://joschu.net/blog/kl-approx.html)).

The first, $k_1=-\log r$, is the definition. Its average is right, and a single value may be negative and large. The second, $k_2=\tfrac12(\log r)^2$, is always positive and varies little, but its average is only approximately right. The third is $k_3=(r-1)-\log r$. The added term has average zero, since $`\mathbb{E}_q[r]=\sum_xq(x)\thinspace p(x)/q(x)=\sum_xp(x)=1`$, so $k_3$ has the right average. It is never negative, because $\log r\le r-1$ for every positive $r$.

One sample with $r=1.1$ gives $\log r=0.0953$, so $k_1=-0.0953$, $k_2=0.0045$ and $k_3=0.1-0.0953=0.0047$. The noise in $k_1$ is of the size of $\log r$, while the quantity we want is of the size of its square. The added term $r-1$ cancels that noise. For the two distributions in the laboratory the true divergence is $0.02048$. The three averages are $0.02051$, $0.02034$ and $0.02048$, and the standard deviations of one sample are $0.201$, $0.006$ and $0.007$.

```python
r = np.random.default_rng(152)
p = np.array([0.5, 0.3, 0.2]); q_ = np.array([0.4, 0.35, 0.25])        # sample from q_, target KL(q_ || p)
true_kl = np.sum(q_ * np.log(q_ / p))
xs = r.choice(3, size=2_000_000, p=q_)
ratio = p[xs] / q_[xs]                                                     # r = p(x)/q(x)
k1 = -np.log(ratio); k2 = 0.5 * np.log(ratio) ** 2; k3 = (ratio - 1) - np.log(ratio)
print("KL(q||p)=%.5f; k1 %.5f (sd %.3f)  k2 %.5f (sd %.3f)  k3 %.5f (sd %.3f)"
      % (true_kl, k1.mean(), k1.std(), k2.mean(), k2.std(), k3.mean(), k3.std()))
assert abs(k1.mean() - true_kl) < 5e-4 and abs(k3.mean() - true_kl) < 5e-4 and (k3 >= 0).all()
```

### A right value can have a surprising gradient

A penalty is used for its gradient, not for its value. There are two ways to add a KL penalty when training a policy $\pi_\theta$ to stay near a reference $`\pi_{\mathrm{ref}}`$.

*In the reward.* Charge each sampled token $`\beta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ as a cost. The policy gradient multiplies this cost, held as a number, by $\nabla\log\pi_\theta$. The average is the gradient of $`\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})`$, as intended.

*In the loss.* Evaluate $k_1$, $k_2$ or $k_3$ on the sample and differentiate that expression directly. GRPO does this with $k_3$. Now $q=\pi_\theta$ and $p=\pi_{\mathrm{ref}}$, so $r=\pi_{\mathrm{ref}}/\pi_\theta$. Only $\pi_\theta$ depends on $\theta$, so $\nabla\log r=-\nabla\log\pi_\theta$ and, by the chain rule, $\nabla r=r\nabla\log r=-r\nabla\log\pi_\theta$. The three gradients are

```math
\begin{aligned}
\nabla k_1&=-\nabla\log r=\nabla\log\pi_\theta,\\
\nabla k_2&=\log r\thinspace\nabla\log r=-\log r\thinspace\nabla\log\pi_\theta=\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}}\nabla\log\pi_\theta,\\
\nabla k_3&=\nabla r-\nabla\log r=(1-r)\nabla\log\pi_\theta .
\end{aligned}
```

Now average over samples from $\pi_\theta$. One fact is needed: $`\mathbb{E}_{\pi_\theta}[\nabla\log\pi_\theta]=\sum_x\nabla\pi_\theta(x)=\nabla1=0`$. The average of $\nabla k_1$ is therefore zero. As a loss, the exact estimator $k_1$ has no effect on average.

For $k_2$, differentiate the true divergence $`\sum_x\pi_\theta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ by the product rule. The first part is $`\sum_x\nabla\pi_\theta\log(\pi_\theta/\pi_{\mathrm{ref}})`$, which equals $`\mathbb{E}[\nabla k_2]`$ because $\nabla\pi_\theta=\pi_\theta\nabla\log\pi_\theta$. The second part is $\sum_x\pi_\theta\nabla\log\pi_\theta=0$. So $k_2$, whose value is biased, has exactly the right gradient.

For $k_3$ the 1 gives zero and the rest is $`-\sum_x\pi_\theta\thinspace\frac{\pi_{\mathrm{ref}}}{\pi_\theta}\nabla\log\pi_\theta=-\sum_x\pi_{\mathrm{ref}}\nabla\log\pi_\theta`$. That is the gradient of $`\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta)`$, with the two distributions exchanged. The value estimates one divergence and the gradient follows the other.

How much does this matter? Close to the reference the two divergences agree to second order, so little changes. Far away they differ. The exchanged one punishes the policy for giving almost no probability to answers that the reference likes, so it protects variety. The original punishes the policy for liking answers that the reference dislikes. The laboratory confirms all three identities on a policy with five actions.

```python
kg = np.random.default_rng(1527)
K_kl = 5
th_kl = kg.normal(size=K_kl); ref_kl = np.exp(kg.normal(size=K_kl)); ref_kl /= ref_kl.sum()
pi_kl = np.exp(th_kl) / np.exp(th_kl).sum()
J_kl = np.diag(pi_kl) - np.outer(pi_kl, pi_kl)                 # d pi / d theta for a softmax
score_kl = np.eye(K_kl) - pi_kl                                # row a: grad log pi(a)
grad_rev = J_kl @ (np.log(pi_kl / ref_kl) + 1)                 # grad KL(pi || ref)
grad_fwd = -(ref_kl @ score_kl)                                # grad KL(ref || pi)
ratio_kl = ref_kl / pi_kl
loss_grads = {"k1 = -log r": score_kl.T @ pi_kl,
              "k2 = (log r)^2/2": score_kl.T @ (pi_kl * np.log(pi_kl / ref_kl)),
              "k3 = r - 1 - log r": score_kl.T @ (pi_kl * (1 - ratio_kl))}
for name, g in loss_grads.items():
    print("%-18s E[grad] vs grad KL(pi||ref): %.2e, vs grad KL(ref||pi): %.2e, norm %.3f"
          % (name, np.abs(g - grad_rev).max(), np.abs(g - grad_fwd).max(), np.linalg.norm(g)))
assert np.allclose(loss_grads["k1 = -log r"], 0) and np.allclose(loss_grads["k2 = (log r)^2/2"], grad_rev)
assert np.allclose(loss_grads["k3 = r - 1 - log r"], grad_fwd)
kl_rev = lambda th: (lambda p_: np.sum(p_ * np.log(p_ / ref_kl)))(np.exp(th) / np.exp(th).sum())
fd = np.array([(kl_rev(th_kl + 1e-6 * e) - kl_rev(th_kl - 1e-6 * e)) / 2e-6 for e in np.eye(K_kl)])
assert np.allclose(fd, grad_rev, atol=1e-8)
print("finite-difference check of grad KL(pi||ref) passed")
```

### Why entropy falls, and how fast

A policy trained on rewards tends to become certain. A small calculation shows when. Let the policy be a softmax over scores $\theta_a$, with entropy $\mathcal H=-\sum_a\pi_a\log\pi_a$. For a softmax, raising the score of $b$ changes the probabilities by $`\partial\pi_a/\partial\theta_b=\pi_a(\mathbb 1[a=b]-\pi_b)`$ (Chapter 2). The derivative of $-\pi_a\log\pi_a$ with respect to $\pi_a$ is $-(\log\pi_a+1)$. By the chain rule,

```math
\frac{\partial\mathcal H}{\partial\theta_b}=-\sum_a(\log\pi_a+1)\thinspace\pi_a(\mathbb 1[a=b]-\pi_b)=-\pi_b(\log\pi_b+1)+\pi_b\sum_a\pi_a(\log\pi_a+1)=-\pi_b(\log\pi_b+\mathcal H).
```

The last step used $\sum_a\pi_a\log\pi_a=-\mathcal H$ and $\sum_a\pi_a=1$. Now change every score by $\eta g_a$ with a small $\eta$ and add the effects:

```math
\Delta\mathcal H\approx-\eta\sum_b\pi_b\big(\log\pi_b-\mathbb{E}_\pi[\log\pi]\big)g_b=-\eta\thinspace\mathrm{Cov}_{a\sim\pi}(\log\pi_a,g_a).
```

It is a covariance because the bracket has average zero under $\pi$. Read it in words: entropy falls when the actions that are already likely are the ones that get pushed up. With two actions of probability $0.8$ and $0.2$ and pushes $+1$ and $-1$, the covariance is $0.16\times(\log0.8-\log0.2)\times2=0.444$, so a step of $0.01$ lowers the entropy by about $0.0044$. If the pushes are exchanged, the entropy rises by the same amount.

This is the normal situation when a pretrained model is trained on rewards it already partly earns. On easy questions it is confident and right, and every update makes it more confident. [Cui et al. (2025)](https://arxiv.org/abs/2505.22617) made this argument for language models and proposed limiting the updates of tokens with a high covariance. A wider upper clip bound (DAPO) and an entropy bonus are other remedies. In the laboratory, $g$ is the advantage for the natural policy gradient (Chapter 29), and $`g_a=\pi_a(A_a-\mathbb{E}_\pi A)`$ for the ordinary one. The formula matches the measured change to within $10^{-8}$.

```python
en = np.random.default_rng(1528)
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
entropy = lambda p_: -np.sum(p_ * np.log(p_))
K_en, eta_en = 6, 1e-4
th_en = en.normal(size=K_en); p_en = softmax(th_en); A_en = en.normal(size=K_en)
for name, g in (("natural PG (g = A)", A_en), ("vanilla PG (g = pi(A - E A))", p_en * (A_en - p_en @ A_en))):
    cov = np.sum(p_en * (np.log(p_en) - p_en @ np.log(p_en)) * (g - p_en @ g))
    actual = entropy(softmax(th_en + eta_en * g)) - entropy(p_en)
    print("%-28s predicted dH %.3e, actual %.3e" % (name, -eta_en * cov, actual))
    assert abs(-eta_en * cov - actual) < 1e-8
```

### Stabilising methods that learn from old data

Critics trained on a replay buffer have their own remedies. Each answers one named failure.

A **target network** is a slowly updated copy of the critic that provides the targets, so the critic does not chase itself. **Two critics with the minimum**, used in TD3 and SAC, reduce the overestimation shown at the start of the chapter. **Returns over several steps** bring a reward to earlier states faster and carry a bias when the old policy differed from the current one. **Layer normalisation in the critic** limits the size of the features and has prevented divergence at high replay ratios and with offline data. **Rescaled targets**, such as PopArt or symlog with two-hot bins, make learning independent of the size of the rewards.

The warning signs are values far above any return that can be achieved, a critic loss that stops falling, and a growing share of inactive units. The first can be checked by a bound: if rewards are at most 1 and $\gamma=0.99$, no value can exceed 100, so a prediction of 400 is a sign of divergence.

## When the data come from a slightly older policy

### Actors, a learner and a delay

Large systems split the work. Many **actors** run the policy in copies of the environment and send their experience to a **learner**, which computes gradients and sends back new weights. By the time a trajectory arrives, the learner's policy has moved on. Data that were on-policy when collected are slightly off-policy when used. The delay, or **staleness**, is counted in learner updates.

**IMPALA** ([Espeholt et al., 2018](https://arxiv.org/abs/1802.01561)) corrects the critic's targets for this. Let $\mu$ be the policy that acted, $\pi$ the current one, and $\delta_t=r_t+\gamma V(x_{t+1})-V(x_t)$ the TD error. Without a delay, the return over $n$ steps can be written as the old value plus discounted TD errors: $V(x_s)+\delta_s+\gamma\delta_{s+1}+\dots$, because all the intermediate values cancel. **V-trace** puts a weight on each term:

```math
v_s=V(x_s)+\sum_{t=s}^{s+n-1}\gamma^{t-s}\Big(\prod_{i=s}^{t-1}c_i\Big)\rho_t\delta_t,\qquad
\rho_t=\min\Big(\bar\rho,\frac{\pi(a_t\mid x_t)}{\mu(a_t\mid x_t)}\Big),\quad
c_i=\min\Big(\bar c,\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}\Big).
```

The weight $\rho_t$ asks: would the current policy also take this action? The product of the $c_i$ asks the same of every action on the way there. Both are cut at a maximum, usually 1, because a product of ratios can become enormous.

Take two steps with $\gamma=0.9$, TD errors $\delta_0=1$ and $\delta_1=2$, and ratios $0.5$ and $3$. With both limits at 1, the weights are $\rho_0=c_0=0.5$ and $\rho_1=1$. The correction is $0.5\cdot1+0.9\cdot0.5\cdot1\cdot2=1.4$. Without a delay it would be $1+1.8=2.8$. The code computes the sum from the last step backwards, as for GAE. With equal policies it returns the ordinary $n$-step return.

```python
def vtrace(v, v_boot, r, rho, gamma, rho_bar=1.0, c_bar=1.0):
    T = len(r); vs = np.zeros(T); acc = 0.0
    v_next = np.append(v[1:], v_boot)
    rho_c = np.minimum(rho_bar, rho); c = np.minimum(c_bar, rho)
    delta = rho_c * (r + gamma * v_next - v)
    for t in reversed(range(T)):
        acc = delta[t] + gamma * c[t] * acc
        vs[t] = v[t] + acc
    return vs
r = np.random.default_rng(3)
T, gamma = 6, 0.9
v, rew_, boot = r.normal(size=T), r.normal(size=T), 0.7
nstep = np.array([sum(gamma ** (k - t) * rew_[k] for k in range(t, T)) + gamma ** (T - t) * boot for t in range(T)])
assert np.allclose(vtrace(v, boot, rew_, np.ones(T), gamma), nstep)     # on-policy: n-step return
vs_off = vtrace(v, boot, rew_, np.full(T, 0.3), gamma)
print("V-trace equals the n-step return on-policy; off-policy target at t=0: %.3f vs n-step %.3f" % (vs_off[0], nstep[0]))
```

### What the cut changes in the end

Cutting the ratios reduces noise. Does it also change the answer? It does, and we can say exactly how. Suppose learning has settled at values $V$. Then the average correction must be zero. The later terms are corrections of the same kind at later states, so they vanish when the first one vanishes everywhere. (Conversely, let $M$ be the transition matrix weighted by $\mu c$. The total correction is $(I-\gamma M)^{-1}$ times the first one. The rows of $M$ sum to at most 1, so this inverse exists and the first one must be zero.) The condition at each state is

```math
\sum_a\mu(a\mid x)\min\Big(\bar\rho,\frac{\pi(a\mid x)}{\mu(a\mid x)}\Big)\Big(r(x,a)+\gamma\mathbb{E}[V(x')\mid x,a]-V(x)\Big)=0 .
```

Multiply the $\mu$ into the minimum. The weight of action $a$ is $\min(\bar\rho\mu,\pi)$. Divide by the sum of the weights, and they become probabilities:

```math
\pi_{\bar\rho}(a\mid x)=\frac{\min\big(\bar\rho\mu(a\mid x),\pi(a\mid x)\big)}{\sum_b\min\big(\bar\rho\mu(b\mid x),\pi(b\mid x)\big)} .
```

The condition is now the Bellman equation of the policy $\pi_{\bar\rho}$. V-trace learns the value of that policy, not of $\pi$.

An example with two actions: $\pi=(0.9,0.1)$, $\mu=(0.5,0.5)$ and $\bar\rho=1$. The weights are $\min(0.5,0.9)=0.5$ and $\min(0.5,0.1)=0.1$, with sum $0.6$. The policy evaluated is $(0.833,0.167)$, between the two. With no limit it is $\pi$. As $\bar\rho$ goes to 0 it becomes $\mu$.

The limit $\bar c$ does not appear in the result. It only decides how fast corrections travel back through time. So one limit buys less variance with bias, and the other buys it with speed.

**Retrace** ([Munos et al., 2016](https://arxiv.org/abs/1606.02647)) does the same for action values $Q(x,a)$. Its TD error is $`\delta_t=r_t+\gamma\mathbb{E}_{a\sim\pi}Q(x_{t+1},a)-Q(x_t,a_t)`$. The action $a_t$ is given, not chosen, and the next action is averaged under $\pi$. The first correction therefore needs no ratio at all, and at the true $Q^\pi$ its average is zero for any $\mu$. Only later corrections carry the weights $c_i=\lambda\min(1,\pi/\mu)$. Retrace thus has the right fixed point whatever policy collected the data.

The laboratory checks this with exact averages in a world of five states and three actions. V-trace with no limit gives the values of $\pi$. With limits it gives the values of $\pi_{\bar\rho}$ to within $4\times10^{-11}$, and these differ from those of $\pi$ by up to $1.07$ and $2.22$. The two settings with $\bar\rho=1$ have the same result and need 504 and 573 iterations. Retrace gives $Q^\pi$ both times.

```python
mdp = np.random.default_rng(1522)
nS_v, nA_v, gam_v = 5, 3, 0.9
P_v = mdp.dirichlet(np.ones(nS_v), size=(nS_v, nA_v))           # P[s, a, s']
R_v = mdp.normal(size=(nS_v, nA_v))
pi_t = mdp.dirichlet(np.ones(nA_v) * 0.5, size=nS_v)             # target policy, fairly deterministic
mu_b = mdp.dirichlet(np.ones(nA_v) * 2.0, size=nS_v)             # behaviour policy, more uniform
def value_v(pol):
    return np.linalg.solve(np.eye(nS_v) - gam_v * np.einsum('sa,sat->st', pol, P_v), (pol * R_v).sum(1))
def vtrace_op(V, rho_bar, c_bar, n=80):
    """Expected V-trace target under mu, computed exactly: sum_t gamma^t E[c_s..c_(t-1) rho_t delta_t]."""
    rho = np.minimum(rho_bar, pi_t / mu_b); c = np.minimum(c_bar, pi_t / mu_b)
    drift = (mu_b * rho * (R_v + gam_v * P_v @ V - V[:, None])).sum(1)
    M = np.einsum('sa,sat->st', mu_b * c, P_v)
    D, acc = np.eye(nS_v), np.zeros(nS_v)
    for t in range(n):
        acc += gam_v ** t * D @ drift; D = D @ M
    return V + acc
def vtrace_solve(rho_bar, c_bar, tol=1e-12):
    V = np.zeros(nS_v)
    for k in range(1, 10_000):
        V_new = vtrace_op(V, rho_bar, c_bar)
        if np.abs(V_new - V).max() < tol: return V_new, k
        V = V_new
def pi_rho(rb):
    m = np.minimum(rb * mu_b, pi_t); return m / m.sum(1, keepdims=True)
V_pi_v, V_mu_v = value_v(pi_t), value_v(mu_b)
for rb, cb in ((np.inf, np.inf), (1.0, 1.0), (1.0, 0.5), (0.5, 0.5)):
    V, iters = vtrace_solve(rb, cb)
    print("rho_bar=%-4s c_bar=%-4s iterations %3d  |V-V^pi| %.2f  |V-V^pi_rho| %.1e  |V-V^mu| %.2f"
          % (rb, cb, iters, np.abs(V - V_pi_v).max(), np.abs(V - value_v(pi_rho(rb))).max(), np.abs(V - V_mu_v).max()))
    assert np.abs(V - value_v(pi_rho(rb))).max() < 1e-9
def retrace_op(Q, lam, n=80):
    c = lam * np.minimum(1.0, pi_t / mu_b)
    delta = R_v + gam_v * P_v @ (pi_t * Q).sum(1) - Q
    M = np.einsum('sat,tb->satb', P_v, mu_b * c).reshape(nS_v * nA_v, nS_v * nA_v)
    D, acc = np.eye(nS_v * nA_v), np.zeros(nS_v * nA_v)
    for t in range(n):
        acc += gam_v ** t * D @ delta.ravel(); D = D @ M
    return Q + acc.reshape(nS_v, nA_v)
Q_pi_v = R_v + gam_v * P_v @ V_pi_v
for lam in (1.0, 0.5):
    Q = np.zeros((nS_v, nA_v))
    for _ in range(300): Q = retrace_op(Q, lam)
    print("Retrace lambda=%.1f: |Q - Q^pi| %.1e" % (lam, np.abs(Q - Q_pi_v).max()))
    assert np.abs(Q - Q_pi_v).max() < 1e-9
```

### Ratios for whole answers

For a language or vision–language model the reward is given to a whole answer of $L$ tokens. The importance ratio of the answer is the product of the token ratios, $w=r_1r_2\cdots r_L$. Even small differences grow. If each token is 5 percent more likely, 100 tokens give $1.05^{100}=131$.

Now let the differences be random. Suppose $\log r_t$ is normal with variance $\sigma^2$, independent over tokens, and shifted so that $r_t$ has average 1. The sum of $L$ such logarithms has variance $L\sigma^2$, and the standard formula for the exponential of a normal variable gives

```math
\mathrm{sd}(w)=\sqrt{e^{L\sigma^2}-1}.
```

With $\sigma=0.05$ this is $0.20$ for 16 tokens, $0.95$ for 256 and $12.9$ for 2,048. The laboratory measures $0.20$ and $0.95$. At 256 tokens about 80 percent of the ratios are already outside $[0.8,1.25]$. At 2,048 tokens it measures $9.0$ and not $12.9$. The formula is right, and 20,000 samples are too few: most of the spread comes from rare enormous ratios that the sample did not contain. A weight whose spread cannot even be measured is not usable.

**Token-level methods** (PPO, GRPO) apply a ratio and a clip to each token and give all tokens the same advantage. This is stable and is not an exact correction: the correct weight for a token would also include the ratios of the earlier tokens. It is a good approximation only while the two policies are close.

**GSPO** ([Zheng et al., 2025](https://arxiv.org/abs/2507.18071)) argues that a reward for a whole answer needs one ratio for the whole answer. To keep it in range it takes the geometric mean, $s=(r_1r_2\cdots r_L)^{1/L}$, and clips $s$. Its logarithm is an average, with variance $\sigma^2/L$ in place of $L\sigma^2$. Its spread is $0.012$, $0.003$ and $0.001$ for the three lengths. Note what was given up: $s$ is not the importance ratio, so this too is a stable surrogate and not an unbiased correction. The authors report more stable training than GRPO, above all for mixture-of-experts models, in which a small change of the weights can send a token to a different expert and change its ratio abruptly. These are results reported by the authors.

**CISPO** ([MiniMax, 2025](https://arxiv.org/abs/2506.13585)) cuts the ratio and keeps the gradient. PPO's clip sets the gradient of a clipped token to zero, so that token teaches nothing. CISPO multiplies $\nabla\log\pi_\theta$ by the ratio limited to a maximum and treated as a constant. With a limit of 2 and a ratio of 5, the token contributes with weight 2 instead of 0. The authors' reason is that rare tokens at which reasoning takes a new turn were often the clipped ones.

### Two programs that should agree and do not

Answers are generated by an inference engine and gradients are computed by a training framework. They use different numerical kernels, different batching, sometimes different precision. With identical weights they still give slightly different probabilities. So the policy that sampled is not exactly the policy that is trained. [Yao et al. (2025)](https://fengyao.notion.site/off-policy-rl) described the gap and proposed **truncated importance sampling**: record the sampler's probabilities, and multiply each token's gradient by $\min(\pi_\theta/\mu,C)$.

The laboratory makes the gap large on purpose, in a policy with six actions, so that its effect is visible. Without a correction, the average gradient has a cosine of $-0.11$ with the true gradient: it points slightly the wrong way. Full weighting removes the bias (an error of $0.002$ against a gradient length of $0.041$) and makes single samples noisier, with typical length $0.54$ in place of $0.41$. Truncation at $1.2$ lies between, with a cosine of $0.54$ and a typical length of $0.46$. The gap in a real system is much smaller. The first thing to do is to measure it: score the same tokens with both programs and log the difference.

```python
seq = np.random.default_rng(1521)
sigma_lr = 0.05                                                # sd of the per-token log-ratio log(pi/mu)
for L in (16, 256, 2048):
    lw = seq.normal(-0.5 * sigma_lr ** 2, sigma_lr, size=(20_000, L))   # E[exp(lw)] = 1 per token
    w_seq, w_geo = np.exp(lw.sum(1)), np.exp(lw.mean(1))
    print("L=%5d  sequence ratio: mean %.3f, sd %.3f, share outside [0.8,1.25] %.3f;  geometric-mean ratio sd %.4f"
          % (L, w_seq.mean(), w_seq.std(), np.mean((w_seq < 0.8) | (w_seq > 1.25)), w_geo.std()))
    print("   predicted sd of sequence ratio sqrt(exp(L s^2)-1) = %.3f" % math.sqrt(math.expm1(L * sigma_lr ** 2)))
K_m = 6
th_m = seq.normal(size=K_m); reward_m = seq.random(K_m)
pi_m = np.exp(th_m) / np.exp(th_m).sum()
mu_logits = th_m + seq.normal(0, 0.6, K_m); mu_m = np.exp(mu_logits) / np.exp(mu_logits).sum()   # the sampler
grad_true_m = pi_m * (reward_m - pi_m @ reward_m)              # exact gradient of E_pi[r] for a softmax
def mismatch_estimate(weight, n=200_000):
    a = seq.choice(K_m, size=n, p=mu_m)
    g = (weight(pi_m[a] / mu_m[a]) * reward_m[a])[:, None] * (np.eye(K_m)[a] - pi_m)
    return g.mean(0), np.sqrt((g ** 2).sum(1).mean())
for name, wf in (("no correction", lambda q: np.ones_like(q)), ("full IS", lambda q: q),
                 ("truncated IS (C=1.2)", lambda q: np.minimum(q, 1.2))):
    g, rms = mismatch_estimate(wf)
    print("%-20s bias norm %.4f (true norm %.4f), cosine %.3f, rms per-sample norm %.3f"
          % (name, np.linalg.norm(g - grad_true_m), np.linalg.norm(grad_true_m),
             g @ grad_true_m / np.linalg.norm(g) / np.linalg.norm(grad_true_m), rms))
```

## Reinforcement learning for multimodal foundation models

A large pretrained model already knows how to see and speak. Reinforcement learning is used to change what it does with that knowledge. The methods below differ in where the reward comes from and in what counts as an action: a word, a step of image generation, or a movement of a robot.

### Learning from answers that can be checked

Give a vision–language model a photograph and ask "How many red cars are there?" If the true number is known, a small program can mark the answer. Such a program is a **verifier**, and learning from it is called reinforcement learning with verifiable rewards. Counting, reading values from charts and documents, geometry problems and locating objects can all be marked in this way.

**GRPO** ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) is the most common algorithm. For one question it samples a group of $G$ answers, marks each, and compares them with each other. The advantage of answer $i$ is

```math
\hat A_i=\frac{R_i-\mathrm{mean}(R)}{\mathrm{std}(R)} .
```

*By hand.* Eight answers have the rewards $1,0,0,1,0,0,0,0$. The mean is $0.25$. The variance of a list of zeros and ones is $0.25\times0.75=0.1875$, and its square root is $0.433$. A correct answer gets $0.75/0.433=1.73$, a wrong one $-0.25/0.433=-0.58$. The sum is $2(1.73)-6(0.58)=0$. Tokens of the two correct answers become more likely and tokens of the others less likely.

The group mean plays the part of the critic: it estimates how hard this question is. That is why GRPO needs no value network. PPO, by contrast, trains a critic that can also judge the middle of an answer, at the cost of another large network. GRPO gives every token of an answer the same credit.

### Groups that teach nothing

If all eight answers are right, or all are wrong, every advantage is zero. The computation spent on that group is lost. How often does it happen? If one answer is right with probability $p$, all $G$ are right with probability $p^G$ and all are wrong with probability $(1-p)^G$. So a group is informative with probability

```math
1-p^G-(1-p)^G .
```

For $G=8$ this is $0.992$ at $p=0.5$, $0.570$ at $p=0.1$, and only $0.149$ at $p=0.02$. Questions that are far too hard and questions that are far too easy waste computation in the same way. Three responses are common: choose questions of medium difficulty for the current model, drop the uninformative groups and sample others, or use larger groups for hard questions. With $p=0.02$, a group of 64 is informative with probability $0.726$. In code, the standard deviation of such a group is zero, so a small constant must be added before dividing.

Rewards with more levels help with the all-wrong case. A **sparse** reward says only whether the final answer is right. A **dense** one also pays for partial progress, for example for locating the right part of the chart. It gives a signal earlier, and every part of it is one more thing that can be exploited.

```python
def informative(p, G):                                    # probability a group of G is not all-equal
    return 1 - p ** G - (1 - p) ** G
for pr in (0.02, 0.1, 0.5, 0.9, 0.98):
    print("pass rate %.2f: informative groups at G=8: %.3f" % (pr, informative(pr, 8)))
rew = np.array([1, 0, 0, 1, 0, 0, 0, 0], float)
adv = (rew - rew.mean()) / (rew.std() + 1e-6)
assert abs(adv.sum()) < 1e-9 and np.allclose(adv[rew == 1], adv[0])
print("group advantages", np.round(adv, 3))
```

### The whole objective, piece by piece

For a question $q$, including its image, the policy $\pi_{\mathrm{old}}$ samples answers $o_1,\dots,o_G$. Answer $i$ has $|o_i|$ tokens. GRPO maximises

```math
\mathcal{J}(\theta)=\mathbb{E}\left[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\Big(\min\big(r_{i,t}\hat A_i,\ \mathrm{clip}(r_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)-\beta\thinspace k_3(i,t)\Big)\right].
```

The ratio $r_{i,t}$ compares the probability of token $t$ under the current policy with its probability under $\pi_{\mathrm{old}}$. The minimum is the PPO clip. The last term, with weight $\beta$, is the KL estimator of the previous section, evaluated on this token, and it keeps the model near a frozen reference. The two averages run over tokens and answers.

Each piece has been questioned, and a candidate should be able to say why.

*Dividing by the length of the answer.* Each answer has the same total weight, so a token in a long answer counts less. A wrong answer of 1,000 tokens is punished ten times less per token than a wrong answer of 100. The model can learn to be long when it is wrong. *Dividing by the standard deviation.* A group with one success in eight has standard deviation $0.331$, and the success gets $0.875/0.331=2.65$. In a group with four of eight, a success gets 1. Very easy and very hard questions thus receive more weight, whether or not that was wanted. **Dr. GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)) removes both divisions. Chapter 36 derives the biases.

*The symmetric clip.* A token of probability $0.01$ can rise at most to $0.012$ in one batch before its gradient stops. **DAPO** ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)) raises the upper limit, so that rare tokens can grow and variety survives. It also drops uninformative groups, averages over all tokens of the batch and not per answer, and penalises answers that run into the length limit. *The KL term.* Several recipes with verifiable rewards drop it. A verifier is harder to fool than a learned reward model, so there is less need to stay near the reference, and the term slows learning. *The token ratio.* GSPO replaces it by a ratio for the answer, and CISPO removes the zero gradient, as described above.

### What has to be in memory, and what slows it down

GRPO uses up to three copies of the model: the one being trained, a frozen reference for the KL term, and a copy in the inference engine that samples answers. PPO adds a critic. A learned reward model, if there is one, comes on top. For 7 billion parameters in 16-bit numbers, one copy takes 14 GB. The trained copy also needs 14 GB of gradients and, with the Adam optimiser in 32-bit numbers, two further values per parameter, 56 GB. Together with the two frozen copies this is $84+14+14=112$ GB, before activations and caches. Dropping the KL term removes the reference. Training only low-rank adapters (Chapter 35) removes most of the optimiser's part.

Sampling, not the gradient step, usually takes most of the time, and its length varies. If 63 answers need 10 seconds and one needs 100, a system that waits for all of them uses only $(63\cdot10+100)/(64\cdot100)=11$ percent of the sampling capacity. Limits on length help. So does **asynchronous** training: start the update with the answers that are ready while others continue. The answers that arrive later come from an older policy, so the system must record which version produced them, limit the age, and use the ratios of the previous section.

### Faults that come with images

**A wrong perception with a sensible argument.** The model misreads a bar as 40 in place of 60 and then reasons correctly. The final mark is 0 and does not say which part failed. A right answer can also follow from two errors. Sort failures by type, by asking the perception question separately. Rewards for the perception step, such as correct text or a correct box, separate the two.

**Cheating the verifier.** This is **reward hacking**: a higher reward without the intended behaviour. If the program accepts an answer whenever the right number appears anywhere, listing many numbers wins. If a box is rewarded for covering the object, the best box is the entire image. Intersection over union (Chapter 50) stops this, because it divides by the area of the union. Run a **shadow evaluation** during training: a second, stricter judge or a person marks a sample of the same answers, and nothing is trained on its marks. If the training reward rises and the shadow mark does not, the model is learning the verifier.

**Answering without looking.** If most bananas in the data are yellow, "What colour is the banana?" can be answered from language alone. Test with the image removed, and with another image under the same question. The answer must change when the image changes it.

### A reward for finding objects

**Visual-RFT** ([Liu et al., 2025](https://arxiv.org/abs/2503.01785)) applies the recipe to object detection. Predicted boxes are matched to true ones in order of confidence. An unmatched box counts as IoU 0. The reward combines the average IoU over the *predicted* boxes, a term that rewards confidence in matched boxes and doubt in the others, and a term for the output format.

The average over predicted boxes matters. A model finds an object with IoU $0.8$, average $0.8$. If it adds three random boxes, the average falls to $0.2$. If the average were over the true objects, the extra boxes would cost nothing. The opposite fault remains: with two objects, predicting only the easy one still gives $0.8$. A good evaluation therefore reports recall too. The authors report large gains over supervised fine-tuning when only a few examples are available.

### New abilities, or more reliable use of old ones?

Training may teach a model to solve questions that it could not solve, or make it choose more often an answer that it could already produce. **pass@k** separates the two: the probability that at least one of $k$ sampled answers is right. If one answer is right with probability $q$, then $\mathrm{pass@}k=1-(1-q)^k$. A model with $q=0.05$ solves the question once in 20 trials on average, and $\mathrm{pass@}64=0.96$. The ability is present and rarely used.

[Yue et al. (2025)](https://arxiv.org/abs/2504.13837) compared trained models with the models they started from, in mathematics, code and visual reasoning. The trained ones win at $k=1$. At large $k$ the original models match or beat them. Their reading is that this training mostly concentrates probability on solutions the model already had, and loses others. Whether longer or different training creates new abilities is still debated.

The laboratory shows how the loss can happen. One policy chooses among ten strategies for all questions. For 180 questions strategy 0 works, and for half of these strategy 1 works too. For 20 questions only strategy 7 works, and the initial policy chooses it with probability $0.085$. After 400 updates with groups of 8, pass@1 rises from $0.255$ to $0.898$, while pass@256 falls from $1.000$ to $0.907$. The entropy falls from $2.229$ to $0.021$, and the probability of strategy 7 to $0.0003$. The questions share parameters. Improving the common case takes probability from the rare strategy, and the hard questions seldom produce a success that would defend it.

This suggests the remedies: limit the loss of entropy, give informative hard questions more weight, and report pass@k at large $k$ before claiming better reasoning.

```python
K_s, G_s, n_prompts = 10, 8, 200
solves = np.zeros((n_prompts, K_s), bool)
solves[:180, 0] = True; solves[:180, 1] = en.random(180) < 0.5       # most prompts: strategy 0, sometimes 1
solves[180:, 7] = True                                                # 10 percent of prompts: only strategy 7 works
th_s = np.zeros(K_s); th_s[0] = 1.0                                   # the base model already prefers strategy 0
def sharpening_report(tag):
    p_ = softmax(th_s); q = solves @ p_                               # per-prompt success probability
    pk = lambda k: np.mean(1 - (1 - q) ** k)
    print("%-6s entropy %.3f  pass@1 %.3f  pass@16 %.3f  pass@256 %.3f  pi(strategy 7) %.4f"
          % (tag, entropy(p_), pk(1), pk(16), pk(256), p_[7]))
    return pk(1), pk(256)
before = sharpening_report("before")
for _ in range(400):
    p_ = softmax(th_s); grad = np.zeros(K_s)
    for j in en.integers(0, n_prompts, 16):                           # a batch of 16 prompts
        a = en.choice(K_s, size=G_s, p=p_); rw = solves[j, a].astype(float)
        if rw.std() == 0: continue                                    # all-equal group: no signal
        adv = (rw - rw.mean()) / rw.std()
        grad += ((np.eye(K_s)[a] - p_) * adv[:, None]).sum(0) / G_s
    th_s += 0.5 * grad / 16
after = sharpening_report("after")
assert after[0] > before[0] and after[1] < before[1]
```

During training, watch the signals in this order. The share of informative groups shows whether there is any signal. The entropy and the number of distinct answers per group show a collapse, usually before the reward does. The KL and the clip fraction show updates that are too large. The length of answers shows the length bias. The shadow evaluation shows cheating. The training reward alone shows none of these.

### Learning from preferences

Some qualities have no program that checks them, such as whether a description is helpful. People, or a model, compare two answers, and a **reward model** learns to predict the choice. Reinforcement learning then increases the predicted reward, or direct preference optimisation (Chapter 36) learns from the pairs without this loop.

An important use is **hallucination**, the description of things that are not in the image. LLaVA-RLHF ([Sun et al., 2023](https://arxiv.org/abs/2309.14525)) gives the reward model factual information about the image, so that it can notice an invention. RLHF-V ([Yu et al., 2024](https://arxiv.org/abs/2312.00849)) asks people to correct the exact words that are wrong, which says far more than one mark for the whole text. Reward models have a known weakness here. People tend to prefer detailed descriptions, and detail gives more chances to invent. The comparison data must contain long descriptions that lose because they are wrong.

### Image generators as policies

A diffusion model (Chapter 24) makes an image in many small steps, from pure noise to a picture. Can it be trained to please a judge? **DDPO** ([Black et al., 2024](https://arxiv.org/abs/2305.13301)) observed that the steps are a sequence of decisions. With $c$ the prompt, the state is the current noisy image $x_t$, the action is the next, less noisy image $x_{t-1}$, and the reward comes at the end, for the finished image $x_0$. In each step the action is drawn from a normal distribution whose mean the network predicts, so its log-probability is known. REINFORCE applies directly:

```math
\nabla_\theta J=\mathbb{E}\left[r(x_0,c)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(x_{t-1}\mid x_t,c)\right].
```

*By hand.* In one dimension, a step has mean $m=0$ and standard deviation $\sigma=0.5$, and the sample is $0.4$. The log-density is $-(x-m)^2/(2\sigma^2)$ plus a constant, so its derivative with respect to $m$ is $(x-m)/\sigma^2=1.6$. With advantage $+1$ the mean moves toward the sample, and with advantage $-1$ away from it. That is the entire mechanism, repeated for every step and pixel.

The sampler must be random. A deterministic sampler always produces the same next image, so there is nothing to compare and no density to differentiate. DDPO subtracts an average reward kept for each prompt, and reuses each batch for several steps with PPO's ratio and clip. One of its rewards came from a vision–language model that described the image, compared with the prompt. **DPOK** ([Fan et al., 2023](https://arxiv.org/abs/2305.16381)) adds a KL penalty toward the original generator.

If the judge is a differentiable network, its gradient can be sent back through the sampling steps, as in DRaFT ([Clark et al., 2024](https://arxiv.org/abs/2309.17400)). This needs fewer samples and exploits weaknesses of the judge faster. **Diffusion-DPO** ([Wallace et al., 2024](https://arxiv.org/abs/2311.12908)) learns from pairs of images without a sampling loop.

The typical failure is **over-optimisation**: all images take on the one style that the judge likes. Watch rewards that were not used for training, the variety among images of the same prompt, and the opinion of people.

### Making a deterministic generator random

Many recent image and video generators are **flow models** (Chapter 24). They learn a velocity $v(x,t)$ and move a point from noise to an image without any randomness. DDPO cannot be applied to them as they are. **Flow-GRPO** ([Liu et al., 2025](https://arxiv.org/abs/2505.05470)) and **DanceGRPO** ([Xue et al., 2025](https://arxiv.org/abs/2505.07818)) add randomness in a way that leaves the distribution of images unchanged. How is this possible?

Start with a simple case. Points are distributed as a normal with mean 0 and variance 1. Adding noise spreads them out. Pulling every point a little toward the centre gathers them. With the right pull the two cancel. In one step, multiply each point by $0.995$ and add noise of variance $0.01$. The new variance is $0.995^2+0.01=1.00003$, almost exactly 1. Every point has moved at random, and the cloud as a whole has not changed. The smaller the step, the more exact the balance.

For a general distribution, the pull must point to where the points are denser. This direction is the **score**, the gradient of the log-density $\nabla\log p_t(x)$. For the normal above it is $-x$. Noise of variance $\sigma_t^2\Delta t$ is balanced by a movement of $\tfrac12\sigma_t^2\nabla\log p_t(x)\Delta t$. In the example, $\sigma_t^2\Delta t=0.01$ gives the pull $-0.005x$, as used. The general proof is one line: noise changes the density at the rate $+\tfrac12\sigma_t^2\Delta p_t$, where $\Delta$ here is the sum of second derivatives. The pull changes it at the rate $`-\nabla\cdot(\tfrac12\sigma_t^2p_t\nabla\log p_t)`$. Since $p_t\nabla\log p_t=\nabla p_t$, this is $-\tfrac12\sigma_t^2\Delta p_t$, and the sum is zero.

We still need the score, and the flow model gives only the velocity. The training points are $x_t=(1-t)x_0+t\varepsilon$, with an image $x_0$ and noise $\varepsilon$, and the learned velocity is the average of $\varepsilon-x_0$ given $x_t=x$. Write $\bar\varepsilon$ and $\bar x_0$ for the averages of noise and image given $x$. We know two facts, $v=\bar\varepsilon-\bar x_0$ and $x=(1-t)\bar x_0+t\bar\varepsilon$. Put $\bar x_0=\bar\varepsilon-v$ into the second:

```math
x=(1-t)(\bar\varepsilon-v)+t\bar\varepsilon=\bar\varepsilon-(1-t)v,\qquad\text{so}\qquad \bar\varepsilon=x+(1-t)v .
```

The score follows from the noise. Given $x_0$, the point $x_t$ is normal with mean $(1-t)x_0$ and standard deviation $t$. The gradient of its log-density is $-(x_t-(1-t)x_0)/t^2=-\varepsilon/t$. Averaging over the images that could have led to $x$ gives $\nabla\log p_t(x)=-\bar\varepsilon/t$ (Tweedie's formula, Chapter 24). Hence

```math
\nabla\log p_t(x)=-\frac{x+(1-t)v(x,t)}{t}.
```

Generation runs from $t=1$ to $t=0$, so a deterministic step is $x-v\Delta t$. Add the pull and the noise:

```math
x_{t-\Delta t}=x_t-v\Delta t+\tfrac12\sigma_t^2\nabla\log p_t(x_t)\Delta t+\sigma_t\sqrt{\Delta t}\thinspace\xi,\qquad \xi\sim\mathcal N(0,I).
```

Every step is now a draw from a normal distribution with a known mean and variance. Log-probabilities and ratios exist, and GRPO can be used. The function $\sigma_t$ chooses the amount of exploration. The authors also train with fewer generation steps than they use at the end, to save time. On GenEval, a test of prompts such as "two red cups", they report a rise from 63 to 95 percent for Stable Diffusion 3.5 Medium. These are the authors' own results.

The laboratory uses a distribution with two peaks, for which velocity and score are known exactly. It samples 40,000 points with and without noise. At $t=0.5$ the distances to the true distribution are $0.006$ and $0.010$, and at the end both are $0.031$, small against a width of about 4. Both samplers put half of the points in each peak. Only the random one has log-probabilities.

```python
fl = np.random.default_rng(1529)
means_f, s0_f = np.array([-2.0, 2.0]), 0.3                     # x0 ~ 0.5 N(-2, 0.3^2) + 0.5 N(2, 0.3^2)
def velocity_and_score(x, t):
    var = (1 - t) ** 2 * s0_f ** 2 + t ** 2                     # Var(x_t | component)
    logw = -0.5 * (x[:, None] - (1 - t) * means_f) ** 2 / var
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    resid = x[:, None] - (1 - t) * means_f
    e_eps = (w * t * resid / var).sum(1)                        # E[eps | x_t]
    e_x0 = (w * (means_f + (1 - t) * s0_f ** 2 * resid / var)).sum(1)
    return e_eps - e_x0, -e_eps / t                             # v = E[eps - x0 | x], score = -E[eps | x] / t
x_chk = fl.normal(size=4000); v_chk, sc_chk = velocity_and_score(x_chk, 0.6)
assert np.allclose(sc_chk, -(x_chk + (1 - 0.6) * v_chk) / 0.6)  # the score identity
def flow_sample(stochastic, n=40_000, steps=300, a=0.7):
    ts = np.linspace(1.0, 1e-3, steps + 1)
    x = fl.normal(size=n); logp = np.zeros(n); mid = None
    for t, t_next in zip(ts[:-1], ts[1:]):
        dt = t - t_next
        v, s = velocity_and_score(x, t)
        sig = a * np.sqrt(t) if stochastic else 0.0
        mean = x - dt * (v - 0.5 * sig ** 2 * s)                # reverse-time drift v - (sigma^2/2) score
        x_new = mean + sig * np.sqrt(dt) * fl.normal(size=n)
        if stochastic:                                          # each step is a Gaussian policy
            logp += -0.5 * ((x_new - mean) / (sig * np.sqrt(dt))) ** 2 - np.log(sig * np.sqrt(2 * np.pi * dt))
        x = x_new
        if mid is None and t_next <= 0.5: mid = x.copy()
    return x, mid, logp
def marginal_quantiles(t, qs, n=400_000):
    comp = fl.integers(0, 2, n); xt = (1 - t) * (means_f[comp] + s0_f * fl.normal(size=n)) + t * fl.normal(size=n)
    return np.quantile(xt, qs)
qs = np.linspace(0.01, 0.99, 99)
for name, st in (("ODE", False), ("SDE", True)):
    x0, xm, logp = flow_sample(st)
    print("%s: W1 to the true marginal at t=0.5 %.3f, at t=0 %.3f; share x>0 %.3f; sd of the right mode %.3f; finite trajectory log-density: %s"
          % (name, np.mean(np.abs(np.quantile(xm, qs) - marginal_quantiles(0.5, qs))),
             np.mean(np.abs(np.quantile(x0, qs) - marginal_quantiles(0.0, qs))), np.mean(x0 > 0), x0[x0 > 0].std(),
             bool(st and np.isfinite(logp).all())))
```

### Robots that follow instructions

A **vision–language–action model** (VLA) receives images and an instruction and produces movements. **RT-2** ([Brohan et al., 2023](https://arxiv.org/abs/2307.15818)) writes each movement as text tokens: the range of a joint is cut into 256 bins, and the bin number is the token. A vision–language model can then be fine-tuned on robot data and web data together. **OpenVLA** ([Kim et al., 2024](https://arxiv.org/abs/2406.09246)) is an open model of this kind with 7 billion parameters. **π0** ([Black et al., 2024](https://arxiv.org/abs/2410.24164)) uses a flow model to generate continuous movements.

Many VLA models predict a **chunk** of actions, for example the next 50 movements at 50 per second. A model that needs 100 ms per call can then control the robot smoothly, because one call covers a second. Chunks also shorten imitation errors: 1,000 single steps become 20 decisions, and there are fewer moments at which errors can compound ([Zhao et al., 2023](https://arxiv.org/abs/2304.13705)). The price is reaction time. While a chunk is executed the robot does not react to what it sees, unless the plan is renewed before the chunk ends.

These models are mainly trained by imitation. Three approaches add reinforcement learning. They differ in how they obtain a gradient from a large action model.

*Treat actions as words.* **SimpleVLA-RL** ([Li et al., 2025](https://arxiv.org/abs/2509.09674)) trains in simulation with a reward of 1 for a completed task and 0 otherwise. The log-probability of a chunk is the sum over its tokens, and everything said about groups, clipping and entropy applies. The authors report large gains on two simulated benchmarks and movements that were not in the demonstrations, such as pushing an object where the demonstrations grasp it.

*Compare algorithms.* **RL4VLA** ([Liu et al., 2025](https://arxiv.org/abs/2505.19789)) compared PPO, GRPO and DPO on pick-and-place tasks. PPO did best there, and reinforcement learning improved the understanding of instructions and the robustness of execution more than the robustness to visual changes. A plausible explanation is that a robot episode has many decisions, and a critic can say which one was good while a group comparison gives the same credit to all. The study is evidence for the ranking on its tasks, and this explanation has not been isolated.

*Describe good and bad actions to the model.* A flow model has no convenient log-probability. The **π\*0.6** paper of [Physical Intelligence (2025)](https://arxiv.org/abs/2511.14759) trains a value function and gives the policy an additional input that says whether an action was better than expected. When the robot acts, this input is set to "better". The data combine demonstrations, autonomous attempts and corrections by a person. The paper reports more than twice the throughput on some of its hardest tasks. The authors call the method RECAP.

### Why asking for a good action gives a better policy

Let $\mu$ be the policy that produced the data, and let the input $I$ be 1 when the advantage $A^\mu(s,a)$ is positive. A model that learns to predict the action from the state and $I$ learns, for $I=1$, the distribution of $\mu$ restricted to actions with a positive advantage.

*By hand.* Three actions have probabilities $0.5,0.3,0.2$ and values $Q=1,3,2$. The value of the state is $0.5+0.9+0.4=1.8$, and the advantages are $-0.8,1.2,0.2$. Keep the second and third and renormalise: $0$, $0.6$, $0.4$. The average advantage of the new policy is $0.6\cdot1.2+0.4\cdot0.2=0.80$, while that of the old policy is always 0.

The performance-difference lemma (Chapter 27) turns this into a statement about the whole task. With $J$ the expected return and $d^\pi$ the share of discounted time that the new policy $\pi$ spends in each state,

```math
J(\pi)-J(\mu)=\frac1{1-\gamma}\thinspace\mathbb{E}_{s\sim d^\pi}\thinspace\mathbb{E}_{a\sim\pi}\left[A^\mu(s,a)\right].
```

If the average advantage is at least 0 in every state, the new policy is at least as good. Two conditions are easy to miss. The advantages must be right, and a learned critic is only roughly right. And at least one action must have a positive advantage. Since advantages average to 0 under $\mu$, the only exact exception is a state in which all actions used by $\mu$ are equally good, and there the policy keeps $\mu$.

The new policy only uses actions that occur in the data. This makes it safer offline and also limits it. A softer version multiplies the probabilities by $\exp(A/\beta)$ (advantage-weighted regression, [Peng et al., 2019](https://arxiv.org/abs/1910.00177)). In the example with $\beta=1$ the result is $0.153,0.680,0.167$.

The laboratory computes the exact results in a world of six states. The data policy has a return of $0.284$. Conditioning on positive advantage gives $5.054$, and the exponential weights with $\beta=0.5$ give $5.305$. Always taking the action with the highest $Q^\mu$ gives $7.688$, close to the optimum of $7.827$. The last method wins here because $Q^\mu$ is exact. With real data it would trust guesses about actions that were rarely tried, which is the failure that offline methods try to avoid. Repeating the careful step with new data closes the gap.

```python
ac = np.random.default_rng(1530)
nS_a, nA_a, gam_a = 6, 4, 0.9
P_a = ac.dirichlet(np.ones(nS_a) * 0.5, size=(nS_a, nA_a)); R_a = ac.normal(size=(nS_a, nA_a))
d0_a = np.full(nS_a, 1 / nS_a)
def evaluate_a(pol):
    V = np.linalg.solve(np.eye(nS_a) - gam_a * np.einsum('sa,sat->st', pol, P_a), (pol * R_a).sum(1))
    return V, R_a + gam_a * P_a @ V
mu_a = ac.dirichlet(np.ones(nA_a), size=nS_a)                  # the data-collecting policy
V_mu_a, Q_mu_a = evaluate_a(mu_a); A_mu_a = Q_mu_a - V_mu_a[:, None]
normalise = lambda m: m / m.sum(1, keepdims=True)
policies = {"data policy mu": mu_a,
            "mu | A>0 (advantage-conditioned)": normalise(mu_a * (A_mu_a > 0)),
            "mu exp(A/0.5) (AWR-style)": normalise(mu_a * np.exp(A_mu_a / 0.5)),
            "greedy in Q^mu": np.eye(nA_a)[Q_mu_a.argmax(1)]}
V_opt = np.zeros(nS_a)
for _ in range(2000): V_opt = (R_a + gam_a * P_a @ V_opt).max(1)
for name, pol in policies.items():
    print("%-34s J = %.3f   min_s E[A^mu] = %+.3f" % (name, d0_a @ evaluate_a(pol)[0], np.sum(pol * A_mu_a, 1).min()))
print("optimal J = %.3f" % (d0_a @ V_opt))
assert d0_a @ evaluate_a(policies["mu | A>0 (advantage-conditioned)"])[0] > d0_a @ V_mu_a
```

### Agents that use a computer

A model can also operate a web browser or a desktop: it receives a screenshot and returns a click or typed text. **WebArena** ([Zhou et al., 2024](https://arxiv.org/abs/2307.13854)) and **OSWorld** ([Xie et al., 2024](https://arxiv.org/abs/2404.07972)) provide tasks and programs that check the final state, for example whether the right item is in the basket.

Training such agents needs environments that can be reset exactly, run in thousands of copies, and are sealed so that an agent cannot send a real message or buy something. A reward at the end of 50 steps says little about which step was wrong. Partial checks, a critic, or attempts restarted from the middle of a task help. Episode lengths vary widely, so sampling is asynchronous. The worked design at the end of this chapter builds such a system.

## Turning a practical problem into a reinforcement-learning problem

### First ask whether it is one

Reinforcement learning is needed when actions change the future and when nobody can supply the right action. If either part is missing, a simpler method usually wins. Choosing which of five pictures to show, when the choice does not affect the next visitor, is a **contextual bandit** (Chapter 31). If experts can show the right action, start with **imitation** and use reinforcement learning only to go beyond them. If there is a good simulator, train there and plan for its errors. If there are only logs and trying new actions is dangerous, use **offline** learning and **off-policy evaluation** (Chapter 30). These work only when the logs contain the actions that the new policy would take.

### The reward is the specification

An agent does what the reward pays for. A cleaning robot paid for each piece of dirt collected may empty its bin and collect the dirt again. The reward was a **proxy**, a measurable stand-in for the real goal of a clean floor. A proxy and the goal agree at first, and separate when the proxy is pushed hard. So measure the real goal independently, and watch episodes with unusually high reward.

A **sparse** reward, such as 1 at success, is hard to exploit and gives little to learn from. A **dense** reward guides the agent and offers more to exploit. Suppose we help a robot find a door by paying $+1$ whenever it gets closer. It can step away, for which it pays nothing, and step closer again for another $+1$, forever. It never needs to reach the door.

**Potential-based shaping** (Ng, Harada and Russell, 1999) gives guidance without this fault. Choose any function $\psi(s)$ that says how promising a state is, for example minus the distance to the door. To the reward of a step from $s$ to $s'$ add

```math
F(s,s')=\gamma\psi(s')-\psi(s).
```

With $\gamma=1$ and distances $3,2,3,2$, the three added amounts are $+1,-1,+1$. A step away costs what a step closer pays, so a loop gains nothing. In general, add the discounted amounts along an episode:

```math
\sum_{t=0}^{T-1}\gamma^t\big(\gamma\psi(s_{t+1})-\psi(s_t)\big)=\gamma^T\psi(s_T)-\psi(s_0).
```

Every intermediate term appears once with a plus and once with a minus, and cancels. Set $\psi=0$ at the end states. The total is then $-\psi(s_0)$, which depends only on where the episode started and not on what the agent did. Every policy gains the same amount, so the order of the policies, and the best one, are unchanged. Learning can be much faster, because the guidance arrives at once. If an episode is cut by a time limit, the last term must be handled in the same way as the value at a cutoff.

### Limits are not prices

"Deliver quickly and use at most 50 units of energy" can be written as a reward minus a price times the energy. Which price? Too low, and the limit is broken. Too high, and nothing is delivered. A **constrained Markov decision process** (Altman, 1999) states the limit directly: maximise the expected reward $J_r(\pi)$ while the expected cost satisfies $J_c(\pi)\le d$. Then let an algorithm find the price.

*By hand.* A single decision has three actions with rewards $1,0.6,0.2$ and costs $1,0.3,0$, and the average cost may be at most $0.5$. The first action alone costs too much. The second alone is allowed and leaves some of the budget unused. Mix them, choosing the first with probability $w$: the cost is $w+0.3(1-w)=0.5$, so $w=0.2/0.7=0.286$. The reward is $0.286+0.6\cdot0.714=0.714$. The best policy under a limit can be random, even though without a limit some deterministic policy is always best.

The price that belongs to this limit is the reward gained per unit of cost when moving from the second action to the first: $`\lambda^*=(1-0.6)/(1-0.3)=0.571`$. At this price the first two actions are equally good, $1-0.571=0.6-0.171=0.429$, and the third is worse at $0.2$.

The **Lagrangian** puts price and limit into one expression, $\mathcal L(\pi,\lambda)=J_r(\pi)-\lambda(J_c(\pi)-d)$ with $\lambda\ge0$. The policy maximises it. The price follows a simple rule: raise it while the limit is broken, and lower it while there is budget left, but never below zero:

```math
\lambda\leftarrow\max\big(0,\ \lambda+\eta_\lambda(J_c(\pi)-d)\big).
```

At the optimum the order of the maximum over policies and the minimum over prices does not matter. The reason is that the problem is a linear program when written in the shares of time spent in each state and action (Altman, 1999).

In practice the two updates chase each other. The price reacts after the limit has been broken, the policy then overreacts, and the price falls too late. In the laboratory, over the last 4,000 of 20,000 steps the cost swings between $0.409$ and $0.637$ and the price between 0 and $1.153$. Their averages, $0.497$ and $0.570$, are close to the solution. So the last policy of a run may break the limit even when the average does not. Either average, or damp the swing. **PID Lagrangian** methods ([Stooke et al., 2020](https://arxiv.org/abs/2007.03964)) add a term for the present violation and one for its rate of change. Remember also that the limit holds on average. A limit that must never be broken belongs in a verified safety layer that checks each action.

```python
r_c = np.array([1.0, 0.6, 0.2]); c_c = np.array([1.0, 0.3, 0.0]); d_c = 0.5
best_c = max(((r_c[i] * w + r_c[j] * (1 - w)), i, j, w)         # the optimum mixes two actions on the boundary
             for i in range(3) for j in range(3) if c_c[i] > d_c >= c_c[j]
             for w in [(d_c - c_c[j]) / (c_c[i] - c_c[j])])
print("LP optimum: reward %.4f, mixing action %d with weight %.3f and action %d" % (best_c[0], best_c[1], best_c[3], best_c[2]))
th_c, lam_c, hist_c = np.zeros(3), 0.0, []
for _ in range(20_000):
    p_c = np.exp(th_c - th_c.max()); p_c /= p_c.sum()
    adv_c = (r_c - lam_c * c_c) - p_c @ (r_c - lam_c * c_c)
    th_c += 0.05 * p_c * adv_c                                  # exact policy gradient of the Lagrangian
    lam_c = max(0.0, lam_c + 0.05 * (p_c @ c_c - d_c))          # projected dual ascent on the violation
    hist_c.append((p_c @ r_c, p_c @ c_c, lam_c))
tail_c = np.array(hist_c)[-4000:]
print("last 4000 iterates: cost ranges %.3f-%.3f, lambda %.3f-%.3f; their average: reward %.4f, cost %.4f, lambda %.3f"
      % (tail_c[:, 1].min(), tail_c[:, 1].max(), tail_c[:, 2].min(), tail_c[:, 2].max(), *tail_c.mean(0)))
print("lambda* = (r0 - r1)/(c0 - c1) = %.3f" % ((r_c[0] - r_c[1]) / (c_c[0] - c_c[1])))
```

### Agree on the measurement before the work

A claim such as "the new policy is better" needs five decisions made in advance: the quantity that counts, the current method and how carefully it was tuned, the conditions of the test, the smallest gain that would justify the change, and the safety measures that must not get worse. A gain in a simulator is a gain in a simulator. Say where it was measured.

## The pipeline from simulator to product

### Simulation

Reinforcement learning needs many steps, so speed comes first. Simulators on a graphics processor, such as Isaac Gym ([Makoviychuk et al., 2021](https://arxiv.org/abs/2108.10470)) or the MJX version of MuJoCo, advance thousands of copies of the environment together and keep the images in the memory where the network runs. Drawing the images is often the slowest part. A common way around it is the teacher and student described earlier: a teacher learns quickly from the exact state, and a student learns from images to act like the teacher.

A simulator is never quite right. The difference is the **reality gap**. **System identification** measures the real robot, such as its masses and delays, and sets the simulator accordingly. **Domain randomisation** ([Tobin et al., 2017](https://arxiv.org/abs/1703.06907)) changes colours, lights, camera positions, friction and delays in every episode, so that the real world looks like one more variation. With $\xi$ for the settings of the simulator and $p(\xi)$ for the distribution from which they are drawn, training maximises the average return $`\mathbb{E}_{\xi\sim p}[J(\pi;\xi)]`$.

How wide should the range be? A robot must push a box with a force equal to its friction, which is either $0.5$ or $1.5$, and it cannot see which. A policy without memory does best on squared error with the force 1, and is wrong by $0.5$ every time. Too much variety makes such a policy mediocre everywhere. A policy with memory can push once, see how far the box moved, and use the right force from then on. This is why controllers trained with strong randomisation usually have a memory. Too narrow a range has the opposite fault: the real value lies outside. **Automatic domain randomisation** ([OpenAI et al., 2019](https://arxiv.org/abs/1910.07113)) widens the range only as fast as the policy learns to handle it.

### Collecting and learning

Actors collect and a learner updates, with the corrections for delay described earlier. Log the speed of both. For off-policy methods their ratio is the replay ratio, and it should be a decision and not an accident of the hardware.

Memory needs planning too. One million transitions, each with an observation and a next observation of four frames of $84\times84$ bytes, need $`10^6\cdot2\cdot4\cdot7056=56.4`$ GB. Neighbouring stacks share frames. Storing each frame once and rebuilding the stacks when needed takes $7.1$ GB. Storing the numbers as 32-bit floats would take $225.8$ GB.

```python
N, h, w, stack = 1_000_000, 84, 84, 4
naive = N * 2 * stack * h * w                     # store obs and next_obs, each a stack of 4 uint8 frames
frames = N * h * w                                # store each frame once; stacks are index views
print("1M transitions of 84x84x4 uint8: naive %.1f GB, frame-deduplicated %.1f GB, float32 naive %.1f GB"
      % (naive / 1e9, frames / 1e9, 4 * naive / 1e9))
```

### Evaluation and release

Evaluate on scenes, objects and seeds that were not used to choose the model. Add stress tests: a delayed image, a dirty lens, an unseen room. Sort the failures by kind, because a single success rate does not say what to repair.

A policy that acts in the world has further duties. It must be **fast enough**: a decision that takes 80 ms cannot run a loop with a period of 20 ms. Use a smaller student network, lower-precision numbers, chunks of actions, or a fast simple controller below a slow clever one. It must be **safe**: a short, verified program checks each action against hard limits, and a fallback takes over when something looks wrong. It is **released in stages**. In **shadow mode** the new policy only proposes, the old system acts, and the two are compared. Then a small share of real decisions follows, with automatic return to the old system.

Shadow mode has a limit that is easy to overlook. It shows what the new policy would do and not what would have happened next. The states it sees are those that the old policy produced.

After release, monitor the inputs, the frequencies of the actions, how often people step in, and the results. Record the code version, the simulator version, the settings, the seeds and complete checkpoints, including the state of the optimiser, the normalisation statistics and the random generators.

## Evaluation that supports the conclusion

### Three sources of luck

A method can look good because of the training seed, because of the tasks chosen, or because of a few lucky test episodes. More test episodes of one trained policy reduce only the third. They say how good this policy is. To say that a *method* is better, train it several times. [Henderson et al. (2018)](https://arxiv.org/abs/1709.06560) showed that seeds, implementations and settings can change the ranking of methods. [Agarwal et al. (2021)](https://arxiv.org/abs/2108.13264) showed that conclusions from a few runs can change even when averaged over a whole benchmark, and provided the tools used here.

### An interval from the runs themselves

The **bootstrap** asks: how much would the result vary if we repeated the experiment? We cannot repeat it, so we draw from the runs we have. From ten scores draw ten with replacement, some twice and some not at all, and compute the average. Do this 5,000 times. The middle 95 percent of the averages is the interval. With several tasks, draw the runs separately within each task, so that each task keeps its weight. This is the **stratified** bootstrap. It describes the variation between runs on these tasks and says nothing about other tasks. With only three or four runs it is too optimistic, since the few scores cannot show the full spread.

If both methods used the same seeds and the same test episodes, and the seeds share something that matters, compare them pair by pair. Then resample the pairs, not the two lists.

### An average that one lucky run cannot move

The mean moves with one extreme score. The median ignores almost everything except the middle. The **interquartile mean** (IQM) lies between them: drop the lowest quarter and the highest quarter, and average the rest. With the ten sorted scores $0,0,1,2,3,4,5,6,8,8$, a quarter is two and a half scores. So half of the third score is dropped, and half of the eighth. What remains is $0.5\cdot1+2+3+4+5+0.5\cdot6=17.5$ with weight 5, giving $3.5$.

A **performance profile** shows more: for each threshold, the share of runs that reach it. It makes visible that a method with a good average fails completely in one run of five.

The laboratory applies this to the augmentation experiment from the start of the chapter, with ten seeds per method. The average gain per seed is $0.387$, with an interval from $0.337$ to $0.433$. The augmented version won with every seed. This is strong evidence for this small task, and none about others.

```python
def iqm(x):
    x = np.sort(np.asarray(x).ravel())
    n = len(x)
    left = np.arange(n) / n
    right = (np.arange(n) + 1) / n
    kept_mass = np.maximum(0, np.minimum(right, 0.75) - np.maximum(left, 0.25))
    return np.dot(kept_mass, x) / kept_mass.sum()

assert np.isclose(iqm([0, 0, 1, 2, 3, 4, 5, 6, 8, 8]), 3.5)
assert np.isclose(iqm([0, 1, 2, 3, 20, 20, 20, 20, 20, 20]), 14.8)

def bootstrap_ci(scores, stat, reps=5000, seed=0):
    """scores: (runs, tasks). Resample runs independently within each task (stratified bootstrap)."""
    r = np.random.default_rng(seed); n, m = scores.shape
    vals = [stat(np.stack([scores[r.integers(0, n, n), j] for j in range(m)], 1)) for _ in range(reps)]
    return np.percentile(vals, [2.5, 97.5])

for name, s in (("no augmentation", plain), ("random shift", shift)):
    print("%-16s IQM %.3f  95%% CI %s  mean %.3f  median %.3f"
          % (name, iqm(s), np.round(bootstrap_ci(s[:, None], iqm), 3), s.mean(), np.median(s)))
diff = shift - plain
print("paired difference by seed: mean %.3f, bootstrap 95%% CI %s, wins %d/10"
      % (diff.mean(), np.round(bootstrap_ci(diff[:, None], np.mean), 3), int((diff > 0).sum())))
```

### How often does it win, and how many runs are needed?

The **probability of improvement** is the probability that a random run of method A beats a random run of method B. Compare every pair, count wins, and count ties as one half. For A with scores $3,5$ and B with $2,4$, A wins in the pairs $(3,2),(5,2),(5,4)$ and loses in $(3,4)$, so the value is $0.75$. It does not depend on the scale of the scores. In the augmentation experiment it is 1, because no run of the plain method reached any run of the other. When it is 1 it no longer says how large the gain is.

The number of runs can be planned. Let $s$ be the standard deviation of the paired differences. The average over $n$ pairs has a 95 percent interval of about $\pm1.96s/\sqrt n$. To see an effect $\Delta$ clearly, ask that this be at most $\Delta/2$. Solving for $n$ gives

```math
n\ge\left(\frac{1.96\thinspace s}{\Delta/2}\right)^2=\left(\frac{3.92\thinspace s}{\Delta}\right)^2 .
```

With the measured $s=0.083$, an effect of $0.05$ needs 43 pairs and an effect of $0.02$ needs 266. For $\Delta=0.39$ the formula prints 1, and this number must not be used. One pair gives no standard deviation at all, and the factor $1.96$ assumes many pairs. For few pairs the factor comes from the $t$ distribution (Chapter 4): it is $4.30$ for three pairs and $3.18$ for four. Then three pairs give $4.30\cdot0.083/\sqrt3=0.206$, just over the wanted $0.195$, and four give $0.132$. So a very large effect needs about four pairs, if the guess for $s$ is right. The small gains found in many comparisons cannot be seen with ten seeds of this experiment.

```python
def prob_improvement(x, y):                                      # P(X > Y) + P(X = Y)/2, Mann-Whitney form
    return np.mean((x[:, None] > y[None, :]) + 0.5 * (x[:, None] == y[None, :]))
pe = np.random.default_rng(1532)
poi = prob_improvement(shift, plain)
boot_poi = [prob_improvement(shift[pe.integers(0, 10, 10)], plain[pe.integers(0, 10, 10)]) for _ in range(5000)]
print("P(random shift > no augmentation) = %.3f, bootstrap 95%% CI [%.3f, %.3f]" % (poi, *np.percentile(boot_poi, [2.5, 97.5])))
sd_diff = np.std(shift - plain, ddof=1)
for effect in (0.39, 0.05, 0.02):
    print("sd of paired differences %.3f: resolving a mean difference of %.2f (half-width %.3f) needs about %d paired seeds"
          % (sd_diff, effect, effect / 2, math.ceil((1.96 * sd_diff / (effect / 2)) ** 2)))
```

### A fair comparison

**New situations.** Procgen ([Cobbe et al., 2020](https://arxiv.org/abs/1912.01588)) generates game levels by a program, trains on some and tests on others, and shows that agents can memorise their training levels. The same applies to rooms, objects, camera positions and websites. **Equal budgets.** State whether methods had equal steps or equal computation, and give the baseline as much tuning as the new method. **Ablations.** Remove one part at a time to see which part matters. **Whole curves.** Show learning over time and not only the last point. **Decisions in advance.** Fix the seeds, measures and test sets before looking. Choose settings and checkpoints on one set, and use the final test set once.

## Engineering in PyTorch

### Where the time goes

Training a large language model spends its time in a few huge matrix products. Reinforcement learning with small networks spends it in many small steps between simulator, processor and graphics card. The advice follows from this. Run the policy on a batch of environments, not on one. Keep images as bytes until they are on the graphics card. Replace loops over environments by operations on whole arrays. Use `torch.compile` when many small operations dominate. Measure with `torch.profiler` before changing anything.

Lower precision speeds up large image encoders. Keep log-probabilities and value targets in 32-bit numbers, because a ratio is the exponential of a small difference between two log-probabilities, and rounding errors enter it directly. Several graphics cards share the learner's work as in Chapter 41, while separate servers answer the actors in batches.

Exact repetition of a run helps to find errors: fix the seeds, use one simulator thread, and request deterministic operations. At a large scale this is rarely possible, so differences are handled by statistics.

### Advantages for a whole batch

**Generalised advantage estimation** (GAE, derived in Chapter 29) asks whether things went better than the critic expected. The one-step surprise is $\delta_t=r_t+\gamma(1-d_t)V_{t+1}-V_t$, where $d_t=1$ if the episode truly ended with this step and 0 otherwise. The advantage adds the later surprises with decreasing weight:

```math
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}.
```

*By hand.* Take $\gamma=0.9$, $\lambda=0.5$, rewards $1,0,2$, predictions $V=1,1,1$, and an episode that ends after the third step. The surprises are $\delta_2=2-1=1$, $\delta_1=0+0.9-1=-0.1$ and $\delta_0=1+0.9-1=0.9$. Work from the end: $\hat A_2=1$, $\hat A_1=-0.1+0.45\cdot1=0.35$, $\hat A_0=0.9+0.45\cdot0.35=1.0575$. The second step has a negative surprise and a positive advantage, because it led to a good third step.

In code the loop goes backwards over time and treats all environments at once. A time limit needs care. The true future is not zero, so the value of the last image *before* the reset is used in $\delta_t$. The trace must still stop there, because the next reward in the array belongs to a new episode. Two separate masks are needed, one for the value and one for the trace.

One tempting shortcut fails. Without episode ends, $\hat A_t=\sum_{k\ge t}(\gamma\lambda)^{k-t}\delta_k$, which could be computed as a cumulative sum of $(\gamma\lambda)^k\delta_k$ divided by $(\gamma\lambda)^t$. With $\gamma\lambda=0.9405$, the factor $(\gamma\lambda)^{-255}$ is about six million, and at 2,047 steps it exceeds the largest 32-bit number. The simple backward loop has no such problem.

```python
gae_rng = np.random.default_rng(1533)
E_g, T_g, gam_g, lam_g = 64, 256, 0.99, 0.95
rew_g = torch.tensor(gae_rng.normal(size=(T_g, E_g)), dtype=torch.float32)
val_g = torch.tensor(gae_rng.normal(size=(T_g + 1, E_g)), dtype=torch.float32)
done_g = torch.tensor(gae_rng.random((T_g, E_g)) < 0.02, dtype=torch.float32)   # true terminations
def gae_loop(r, v, d):                                           # reference: one environment at a time
    adv = np.zeros(r.shape)
    for e in range(r.shape[1]):
        last = 0.0
        for t in reversed(range(r.shape[0])):
            nonterm = 1.0 - float(d[t, e])
            delta = float(r[t, e]) + gam_g * float(v[t + 1, e]) * nonterm - float(v[t, e])
            last = delta + gam_g * lam_g * nonterm * last; adv[t, e] = last
    return adv
def gae_vectorised(r, v, d):                                     # loop over time only, all environments at once
    nonterm = 1.0 - d
    delta = r + gam_g * v[1:] * nonterm - v[:-1]
    adv = torch.zeros_like(r); last = torch.zeros(r.shape[1])
    for t in range(r.shape[0] - 1, -1, -1):
        last = delta[t] + gam_g * lam_g * nonterm[t] * last; adv[t] = last
    return adv
assert np.allclose(gae_loop(rew_g, val_g, done_g), gae_vectorised(rew_g, val_g, done_g).numpy(), atol=1e-4)
gl = torch.tensor(gam_g * lam_g, dtype=torch.float32)
for TT in (256, 2048):
    print("T=%4d: rescaling factor (gamma lambda)^-T in float32 = %s" % (TT, float(gl ** -torch.tensor(float(TT - 1)))))
print("vectorised GAE matches the per-environment loop")
```

## Research practice

### Explaining your own work

In a research interview the longest conversation is often about your own project. The interviewer wants to know what the problem was, why it mattered, what you tried, what failed, and which observation changed your mind. Then come the tests: how many seeds, how the baselines were tuned, which part caused the gain, what would show that you are wrong. Chapter 146 covers how to prepare this, and Chapter 62 how to judge claims. A failed idea with a clear reason is a good story. A success that you cannot explain is a weak one.

### From a paper to a product

A benchmark offers cheap resets, unlimited trials, a known reward and no hurry. A product has none of these. To move a method, write down what it assumes, and check each assumption in the new setting. Keep the smallest version that keeps the gain, using the ablations. Test it with noisy sensors, delays and few trials. Count its computation. Then compare it with a well-built simple solution. If a method gives two more points and costs ten times as much, the right decision may be not to use it.

## Open questions, 2025–2026

The summaries of recent papers here come from their abstracts, project pages or blogs unless the chapter derives the result. The numbers are the authors' own measurements.

**Does a larger network help?** For years, larger networks made deep reinforcement learning less stable. With normalisation, residual connections, resets and enough updates per step, they now help: BBF ([Schwarzer et al., 2023](https://arxiv.org/abs/2305.19452)) on Atari with 100,000 steps, SimBa ([Lee et al., 2025](https://arxiv.org/abs/2410.09754)) for continuous control, and DreamerV3. Missing is a theory that predicts which combination preserves the ability to learn at a given size, and a rule for how to divide computation, as exists for language models.

**When can a generated world be trusted for training?** Video models can produce convincing, controllable futures (Chapter 157). A convincing picture is not the same as a correct reward. The open problem is to measure accuracy in the states that a policy will visit, and to prevent the policy from seeking the errors. The caution about uncertain predictions described earlier needs a reliable estimate of uncertainty, which large generative models do not yet give.

**Which correction for long answers?** Dr. GRPO, DAPO, GSPO, CISPO and truncated weights each repair one fault of the basic method. Most tests used text. Less is known for images, where wrong perception and wrong reasoning share one reward, and for agents, whose episodes differ in length by a factor of a hundred.

**Does this training create new abilities?** The answer seems to depend on the initial model, the length of training and the $k$ in pass@k. Few experiments vary these one at a time.

**Which reward for images and video?** Reward models can be exploited, and claims that they were not exploited rely on other learned judges. Rewards for smooth motion, for plausible physics and for following an instruction over time are open problems.

**Robots.** How much of a gain in simulation survives on the real robot? How many real trials does a comparison need? How can a robot explore without breaking things? With 40 trials each, success rates of 85 and 75 percent cannot be told apart, as an exercise below shows.

**Conclusions from few expensive runs.** Large experiments often have a single seed, because one run costs thousands of accelerator-hours. Paired designs, shared random numbers and tests that may stop early can get more from few runs and need more use.

## Worked design: an agent that learns to use office software

**The problem.** A vision–language model operates web applications for expenses, support tickets and spreadsheets. It sees screenshots and a text description of the page, and gets tasks such as "file this receipt under travel and submit it for approval". Trained on human demonstrations, it completes about 40 percent of the internal test tasks. The goal is to raise this by online reinforcement learning and to show that the gain is real.

**Questions to ask first.** Which mistakes are expensive? A wrong amount on a submitted claim is worse than a task left undone. How long may a task take? Which applications must work at release, and which may be added later? The answers decide the reward, the checks and the test set.

**The environment.** Each application runs in a container with a saved database, so an episode can start again from the same state within seconds. Thousands run in parallel. Tasks come from templates filled with random names, amounts and dates. A program checks the final database, not the screenshot: the picture can say "saved" when nothing was saved. The containers have no access to the outside, and e-mails go to a dummy. Some applications and some templates are kept aside for the final test.

**The algorithm.** An episode has up to 30 actions and a reward at the end. For each task the policy makes a group of eight attempts, and all tokens of an attempt receive the advantage relative to the group. A KL penalty keeps the model near the supervised one. Groups teach nothing when all attempts agree. A task with a success rate of 2 percent gives a useful group only 15 percent of the time, while at 40 percent it is 98 percent. So tasks are chosen near the middle, and the choice is updated as the policy improves. If the long tasks do not improve, add checks for intermediate results, such as the right form being open, preferably as a potential, so that opening the form repeatedly pays nothing.

**The systems.** Inference servers propose actions for many environments at once. The learner takes finished episodes, and no episode may be older than two versions of the model. Every token is stored with the probability it had when sampled, for the ratios. How much computation is this? With 2,000 tasks per update, eight attempts, 20 actions on average and two seconds per action, one update needs $2000\cdot8\cdot20\cdot2=640{,}000$ seconds of environment time. With 4,000 environments in parallel this is 160 seconds, if none is idle. This number, not the gradient step, sets the pace.

**What to watch.** Success by application, KL to the supervised model, entropy, length of attempts, share of informative groups, share of invalid clicks. A training reward that rises while success on kept-aside templates does not means that the agent is learning the templates or cheating the check.

**The test.** The deciding number is success on applications and templates that were never used, with five attempts per task. The interval comes from resampling tasks, since the five attempts at one task are not independent evidence about other tasks. Also report how often all five attempts succeed: a user needs reliability. If one attempt succeeds with probability $0.8$ and attempts are independent, all five succeed with probability $0.33$. Old and new models are compared on the same tasks. Ablations remove the choice of tasks and the intermediate rewards. People read a sample of successful attempts, looking for successes reached in a harmful way, such as deleting a record so that a check passes. Each such case becomes a new check.

**The release.** First the agent proposes and a person approves. This is useful at once and yields data. An application is allowed to run without approval when its measured success and its rate of harmful actions meet limits agreed in advance. A drop in either switches it back.

**What a strong answer adds.** It states the main risk: the gain may come from the templates and not from a better ability to use software. It names the test that would show this, success on new applications, before proposing a larger model.

## Interview questions with model answers

**"Why does learning from pixels need so many more steps than learning from states?"** The network has to learn two things at once: what is in the image, and what to do about it. The only teacher for both is the reward, one number per step, and the targets are built from the network's own guesses. The first few images can be memorised. One image does not show speed. And two images that look alike may need different actions, so an error at one spreads to the other. Augmentation, extra prediction tasks, pretrained encoders and world models help because each gives the encoder more to learn from.

**"Why do small random shifts of the image help so much?"** In most control tasks a shift by a few pixels does not change which action is good. A network does not know this. Showing the same step at several positions teaches it, and it also prevents the critic from memorising single images. Averaging the critic over shifts adds a penalty on answers that change with the shift. It hurts when the exact position in the image matters, or when the shift pushes the important object out of the picture.

**"How do you find and repair instability in a PPO run?"** I look at the curves in an order. If KL and clip fraction are large, updates are too big: lower the learning rate, use fewer epochs, or stop when the KL passes a limit. If the explained variance is negative, the critic is worse than a constant: check the scale of the returns and whether time limits are treated as real endings. If the entropy falls at once, check the scale of the rewards and raise the entropy bonus. I change one thing, and confirm it with several seeds.

**"RND or a forward model for a game that contains a television with random pictures?"** RND, or a forward model that predicts only what the actions influence. A forward model in raw pixels can never predict random pictures, so the bonus never ends. RND predicts a fixed function of the current image, which can be learned once the kind of image is familiar. It is not perfect: if every picture is of a new kind, it stays surprised too.

**"What is V-trace, and when is it needed?"** When actors are a few updates behind the learner. It corrects the multi-step target of the critic by weighting each TD error with the ratio of the new to the old probability, cut at a maximum. With no delay it is the ordinary multi-step return. The cut limits noise. Its price is that the critic learns the value of a policy between the old and the new one.

**"Why does GRPO waste computation on very easy and very hard questions?"** It learns from differences inside a group. If all answers are right, or all are wrong, there is no difference and every advantage is zero. The probability of a useful group is $1-p^G-(1-p)^G$. With eight answers and a success rate of 2 percent it is 15 percent. So choose questions by difficulty, use larger groups for the hard ones, or give credit for partial progress.

**"Compare GRPO and PPO."** Both limit how far the policy moves, with a clipped ratio. They differ in the baseline. PPO trains a critic, which can judge every token but costs another large model and may be wrong. GRPO samples several answers to one question and uses their average, which needs no critic and gives all tokens of an answer the same credit. GRPO fits single questions with a checkable answer. For long episodes with many decisions a critic is worth more.

**"How do you know that your new algorithm is better?"** I train both several times, with equal steps, equal computation and equal tuning. I report an interval that comes from the runs, a robust average such as the IQM, and how often one method beats the other. I remove the parts one at a time. I test on levels or scenes not used in development. The final test is used once, after all choices have been made.

**"Your agent works in simulation and fails on the robot. What do you do?"** First find out which part differs. Feed recorded real images to the policy and see whether the perception is wrong. Replay real commands in the simulator and compare the movements and the delays. Measure what can be measured and put it into the simulator. Randomise what cannot be measured, around realistic values. Then fine-tune on a little real data. During all real trials a simple safety controller stays active, and I run enough trials to report a success rate with an interval.

**"How do you train an image generator toward a reward without ruining it?"** Keep it near the original with a KL penalty or by stopping early. Watch rewards that are not trained on and the variety of images for one prompt, and let people compare samples. If the training reward rises while these fall, the generator is exploiting the judge. Sending the judge's gradient through the generator is efficient and makes the exploitation faster.

## Hard interview questions with worked answers

**Q1 (who earned the gain?). "A paper says its contrastive objective improves control from pixels by 15 percent over SAC. What do you check before believing that the objective is the cause?"** I ask first whether the baseline used the same image augmentation. Contrastive methods need augmented images, so a comparison with an unaugmented baseline changes two things at once. Later work on random shifts showed that augmentation alone can explain a large part. The decisive run is the full method with only the contrastive term removed. Then I check seeds and intervals, tuning effort, and equal steps and computation.

**Q2 (KL estimator). "Our KL estimate is sometimes negative and training is noisy. Why?"** The estimator is probably $k_1=-\log r$. The true KL is never negative, but $k_1$ is only right on average, and one sample has the size of $\log r$, much larger than the KL itself. The estimator $k_3=(r-1)-\log r$ has the same average and is never negative. In the laboratory, for a true value of $0.020$, one sample of $k_1$ varies by $0.201$ and one of $k_3$ by $0.007$. If the model and the reference are both in memory, the KL at each token can also be summed over the whole vocabulary without any sampling. A second warning: if the estimate is used as a loss, its gradient is a separate question (Q10).

**Q3 (scale). "The same settings work on one task and diverge on another, whose rewards are a thousand times larger. Repair this without tuning per task."** The critic's error, and so its gradient, grows with the reward. The policy's gradient grows with the advantage. Make both independent of the scale: divide rewards by a running estimate of the spread of the returns, or let the critic predict a symlog value as a classification over bins, and normalise the advantages. Save the running statistics with the checkpoint, otherwise a restarted run sees a different scale. One caution: dividing by the spread hides differences between tasks that may matter if one policy is trained on all.

**Q4 (replay ratio). "Going from 1 to 8 updates per step first helped. Then performance stopped below the baseline. What is happening?"** The likely cause is that the network was fitted too strongly to the first experience and lost the ability to follow new targets. Another is that values are overestimated, and more updates amplify it. To separate them, compare predicted values with returns actually achieved, count inactive units, and test how quickly the network fits a new random target. For lost plasticity, reset the last layers from time to time and keep the buffer. For overestimation, use layer normalisation in the critic and the minimum of several critics.

**Q5 (three seeds). "Over 26 games with 3 seeds each, method A has a mean normalised score of 0.42 and B 0.38. Is A better?"** This does not show it. One game with a huge score can move the mean of 26 games by more than $0.04$: a change of $1.04$ in one game is enough, since $1.04/26=0.04$. I would compute the IQM of both with a stratified bootstrap over the seeds, show the results per game, and give the probability of improvement. With three seeds the intervals may not separate the methods. Then the honest statement is that the data do not decide.

**Q6 (growing boxes). "We reward a model for locating objects. Its boxes grow, the reward rises, and people say that the location got worse. Explain."** The reward pays for size. This happens if it measures how much of the object is covered. A box of $10\times10$ on an object of $5\times5$ covers all of it, although its IoU is only $25/100=0.25$. It can also happen with an IoU threshold set low, since a loose box then earns the full reward. Or the reward for the correct format is large compared with the reward for the location. Look at the answers with the highest reward, plot the box size over training, use the IoU itself or a strict threshold, and keep a set marked by people outside training.

**Q7 (nine of ten). "The policy succeeds 92 percent in simulation and 9 of 10 times on the robot. May we announce 90 percent?"** We may announce nine of ten. The exact 95 percent interval for the true rate goes from 55 to 99.7 percent. The trials may also have been one object in one place, and then they say nothing about others. Choose objects, positions and lights in advance, at random, and run more trials. For a half-width of 5 percentage points near 90 percent, about $1.96^2\cdot0.9\cdot0.1/0.05^2=138$ trials are needed.

**Q8 (design). "Design an experiment to show that a pretrained video encoder helps a navigation policy."** The strongest opponent is the same agent without pretraining, with random shifts and equal tuning. Add an encoder pretrained on single images, so that we learn whether *video* matters, and test the encoder both frozen and fine-tuned. Use the same network and the same steps, five or more seeds, and houses that no encoder and no policy has seen. Report success, path length, learning curves and computation. The claim fails if the agent without pretraining reaches the same result at equal tuning, or if the gain disappears in new houses.

**Q9 (V-trace). "With limits of 1 and a delayed actor, what does the V-trace critic learn? Does lowering $\bar c$ change it?"** It learns the value of the policy with probabilities proportional to $\min(\mu,\pi)$, which lies between the old policy $\mu$ and the new one $\pi$. The reason is that at the end of learning the weighted first correction must average to zero in every state, and its weights are $\mu\min(1,\pi/\mu)=\min(\mu,\pi)$. The limit $\bar c$ is not in this condition. It changes only the speed: 504 iterations for $\bar c=1$ and 573 for $0.5$ in the laboratory. If the bias matters, reduce the delay or raise $\bar\rho$ and accept more noise.

**Q10 (which KL?). "Our loss contains the $k_3$ term of GRPO. Does it penalise the divergence that it estimates?"** The value does, the gradient does not. Differentiate $k_3$ with the sample held fixed and average: the result is the gradient of $`\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta)`$, with the arguments exchanged. Near the reference the two are almost equal, and after a long drift they are not. To get the gradient of $`\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})`$, use $k_2$ as the loss or put the log-ratio into the reward. I would check this with a policy of five actions, where all sums can be written out, before changing the large system.

**Q11 (more or less able?). "Pass@1 on visual mathematics rose from 41 to 58 percent, and pass@64 fell. Is the model better?"** For a user who gets one answer, yes. As a base for more training or for search over many answers, perhaps not: some problems it used to solve sometimes are now never solved. This is what training on common successes does when questions share parameters. In the laboratory pass@1 rises from $0.255$ to $0.898$, while pass@256 falls from $1.000$ to $0.907$. I would look at the lost problems. Remedies are a wider upper clip, more weight for hard questions that still produce successes, and an entropy bonus.

**Q12 (new inference engine). "Training collapses after a switch to a faster inference engine. The weights are identical. Why?"** The probabilities are not identical. The engine uses other kernels or lower precision, or applies a temperature or a cut to the $k$ most likely tokens that the trainer does not know. The samples then come from a policy that differs from the trained one. First check: score the same tokens with both programs, and plot the difference. A few large differences point to a cut or a wrong template, many small ones to precision. Repair a configuration error rather than correcting for it. For what remains, use truncated importance weights with the sampler's own probabilities.

**Q13 (perfect prediction). "Our self-prediction loss falls to almost zero, and the agent stops improving. What happened?"** Predicting one's own future representation is easy if the representation is constant. So suspect a collapse. Measure the spread of the representation over a batch and its effective rank. Then look for the usual cause, a gradient that flows into the target. If the target is held fixed and the predictor learns fast, the linear theory says that the representation keeps its size and shape. With a gradient through the target it shrinks steadily. A low loss is good news only if the representation still distinguishes states.

**Q14 (low loss, no learning). "With 16 updates per step the agent learns quickly for 200,000 steps and then stalls. The critic loss is low. Diagnose."** A low loss says that the critic fits the buffer. It does not say that the values are right for the present policy or that the network can still change. I check three things. Do predicted values agree with achieved returns? How many units are inactive, compared with the start? How fast does a copy of the network learn a new target, compared with a fresh network? If the copy is much slower, plasticity is lost. In the laboratory, inactive units went from 14 to 91 percent while the loss on new tasks rose from $0.009$ to $0.364$, and shrinking and perturbing the weights reversed it.

**Q15 (flow model). "Why can DDPO not be applied directly to our rectified-flow model, and what is changed?"** DDPO needs the probability of each step. The sampler of a flow model is deterministic, so there is none, and there is also nothing to explore. Noise can be added if the movement is corrected so that each intermediate distribution stays the same. The correction needs the score, and the score follows from the velocity: $\nabla\log p_t(x)=-(x+(1-t)v)/t$. Each step is then a draw from a normal distribution, and the ratios and advantages of GRPO apply. The amount of noise is a setting: too little gives no exploration, too much gives errors with few steps.

**Q16 (asking for a good action). "Why does a policy improve when we condition it on 'the advantage is positive'? What can go wrong?"** It learns the actions of the data policy, restricted to the better ones. Their average advantage is at least zero in each state, so by the performance-difference lemma the policy is at least as good as the one that produced the data. Wrong advantages can break this, because bad actions are then labelled as good. If nearly all actions carry the same label, the label teaches nothing. And one round is limited to what is in the data: $5.05$ against $7.69$ for the greedy step in the laboratory. More rounds need new data, and on a real robot that costs time and carries risk.

**Q17 (memory and time). "How many models are in memory during GRPO, and what limits the speed?"** Up to three: the trained model, a frozen reference if the KL term is used, and the copy that generates answers. The trained one is the heaviest, because of gradients and optimiser values. With 7 billion parameters the total is about 112 GB before activations. Speed is usually limited by generating answers and by the longest answer of a batch. I would measure how much of the time the generators are idle, limit the length, and start updates before the last answers arrive, with a limit on their age.

**Q18 (design a reward). "A robot should bring a cup to a table. Reward 1 at success gives no learning. The team adds +0.1 whenever the cup gets closer to the table. Comment."** The addition can be farmed: move the cup away, for which nothing is charged, and back again. Pay instead the *change* of a potential, for example minus the distance, so that moving away costs what moving back earns. A closed loop then gains nothing, and the best policy stays the same. Also measure success itself, on episodes that the reward does not touch. Other ways to a first success are demonstrations, or starting episodes with the cup already near the table and moving the start back gradually.

## Exercises

**Exercise 152.1.** Show that $k_3=(r-1)-\log r$ with $r=p(x)/q(x)$ and $x\sim q$ is an unbiased, non-negative estimator of $\mathrm{KL}(q\Vert p)$.

*Solution.* *Average.* The average of the ratio under $q$ is $`\mathbb{E}_q[r]=\sum_xq(x)\frac{p(x)}{q(x)}=\sum_xp(x)=1`$, if $q$ is positive wherever $p$ is. So the part $r-1$ has average zero. What remains is $`\mathbb{E}_q[-\log r]=\mathbb{E}_q[\log(q/p)]`$, and this is the definition of $\mathrm{KL}(q\Vert p)$.

*Sign.* Consider $f(r)=(r-1)-\log r$ for $r>0$. Its derivative is $1-1/r$, which is negative for $r<1$ and positive for $r>1$. So the smallest value is at $r=1$, where $f(1)=0$. Every single sample is therefore at least zero, and not only the average.

**Exercise 152.2.** With binary rewards, group size $G$ and pass rate $p$, derive the probability that a group carries a policy-gradient signal, and find the group size needed for 50 percent informative groups at $p=0.05$.

*Solution.* A group teaches nothing if all its answers are right, with probability $p^G$, or all are wrong, with probability $(1-p)^G$. These cannot both happen, so the probability of a useful group is $1-p^G-(1-p)^G$.

At $p=0.05$ the term $p^G$ is tiny for any group of more than a few. We need $0.95^G\le0.5$. Take logarithms and divide by $\log0.95$. This number is negative, so the inequality turns around: $G\ge\log0.5/\log0.95=0.693/0.0513=13.5$. Fourteen answers are enough. Check: $0.95^{14}=0.488$, so $51.2$ percent of the groups are informative.

**Exercise 152.3.** Verify that V-trace reduces to the n-step return when $\pi=\mu$ and $\bar\rho,\bar c\ge1$.

*Solution.* With $\pi=\mu$ every ratio is 1, and the limits do not cut it. So all weights are 1:

```math
v_s=V(x_s)+\sum_{t=s}^{s+n-1}\gamma^{t-s}\big(r_t+\gamma V(x_{t+1})-V(x_t)\big).
```

Write this out for $n=2$ and $s=0$: $V(x_0)+r_0+\gamma V(x_1)-V(x_0)+\gamma r_1+\gamma^2V(x_2)-\gamma V(x_1)$. The two terms with $V(x_0)$ cancel, and so do the two with $\gamma V(x_1)$. Left are $r_0+\gamma r_1+\gamma^2V(x_2)$. The same happens for any $n$: each intermediate value appears once with a plus, from the step that leads to it, and once with a minus, from the step that leaves it. The result is $v_s=\sum_{t=s}^{s+n-1}\gamma^{t-s}r_t+\gamma^nV(x_{s+n})$, the ordinary $n$-step return.

**Exercise 152.4.** A replay buffer must hold 2 million transitions of 3 by 128 by 128 colour observations with a frame stack of 3. Estimate memory naively and with frame deduplication, in bytes.

*Solution.* One frame has 3 colours and $128\cdot128$ positions with one byte each: $49{,}152$ bytes. A stack of three frames has $147{,}456$ bytes. A transition stores two stacks, the observation and the next one, which is $294{,}912$ bytes. Two million of them need $5.90\cdot10^{11}$ bytes, or 590 GB.

Neighbouring stacks share most of their frames. Storing each frame once needs $2\cdot10^6\cdot49{,}152=9.83\cdot10^{10}$ bytes, or 98 GB, which is one sixth. The stacks are rebuilt when a batch is drawn. The program must not build a stack across the border between two episodes. Compressing each image saves more memory and costs time for decoding.

**Exercise 152.5.** Explain why random-network-distillation bonuses do not suffer from the noisy-TV problem while forward-prediction curiosity does, and describe a situation where RND still misleads exploration.

*Solution.* A forward model must predict the *next* picture. If the television shows random pictures, no amount of training helps, and the error never falls. RND must predict a fixed function of the *present* picture. The random step has already happened, so there is a correct answer that can be learned. If the television repeats a limited set of pictures, or pictures that are alike, the error falls.

RND still misleads when observations keep changing in ways that do not matter: a clock on the wall, a score on the screen, a background that is generated anew. Each picture then looks new. Hiding such regions helps, or features that keep only what the agent can influence.

**Exercise 152.6.** Two algorithms are compared on 10 tasks with 5 seeds each. Describe the stratified bootstrap for the IQM difference and say what is resampled.

*Solution.* For each task and each algorithm there are five scores. One repetition does the following. For task 1 and algorithm A, draw five of its five scores with replacement. Do this separately for every task and both algorithms. Each algorithm now has 50 scores. Compute its IQM: sort the 50, drop the lowest and the highest $12.5$ scores, and average the middle 25. Take the difference between the algorithms. Repeat this some thousand times. The middle 95 percent of the differences is the interval.

The runs are drawn, because the luck of the seed is the uncertainty we want to describe. The tasks are not, because the claim is about these ten. A claim about tasks in general would need the tasks to be a sample from a larger set, and then they would be drawn as well.

**Exercise 152.7.** A policy is evaluated on a real robot for 40 trials and succeeds 34 times; the old controller succeeded 30 times in 40 trials under the same conditions. Is the new policy better? Design a better comparison.

*Solution.* The rates are 85 and 75 percent. Could such a difference arise if both controllers were equally good? Fisher's exact test answers this for two independent groups. It gives a two-sided p-value of about $0.40$: with equal controllers, a table at least as unlikely as this one appears in about 40 percent of such experiments. So the trials do not show an improvement. They do not show that there is none either.

A better design uses pairs. Test both controllers on the same object, position and light, in random order. Pairs in which both succeed or both fail do not say which is better. Only the others count, and McNemar's test compares how many of them each controller won. This removes the differences between easy and hard conditions. Also choose the number of trials in advance from the smallest gain that matters, and let someone who does not know which controller ran decide what counts as success.

**Exercise 152.8.** In DreamerV3's two-hot encoding with bin centres $b_k$, show that the expected bin value equals the encoded scalar, and explain why classification over bins gives gradients independent of the target's scale.

*Solution.* Let $y$ lie between the centres $b_k$ and $b_{k+1}$, with the weight $w=(y-b_k)/(b_{k+1}-b_k)$ on the upper one and $1-w$ on the lower one. The average centre is

```math
(1-w)b_k+wb_{k+1}=b_k+w(b_{k+1}-b_k)=b_k+(y-b_k)=y .
```

For example, $y=7$ between 5 and 10 gives $w=0.4$ and $0.6\cdot5+0.4\cdot10=7$.

*Gradient.* The loss is $-\sum_kq_k\log p_k$, with target weights $q$ and probabilities $p$ from a softmax. Its derivative with respect to logit $k$ is $p_k-q_k$. Both numbers lie between 0 and 1, so the derivative lies between $-1$ and 1, whether $y$ is $0.1$ or $10{,}000$. The squared error $(\hat y-y)^2$ has the derivative $2(\hat y-y)$, which grows with the size of the values.

**Exercise 152.9.** Show that the V-trace fixed point is $V^{\pi_{\bar\rho}}$ and that it does not depend on $\bar c$.

*Solution.* *When does learning stop?* The V-trace target corrects the value of a state by a weighted sum of the TD errors along the path. Let $d(x)$ be the average first correction in state $x$:

```math
d(x)=\sum_a\mu(a\mid x)\min\Big(\bar\rho,\frac{\pi(a\mid x)}{\mu(a\mid x)}\Big)\big(r+\gamma\mathbb{E}[V(x')]-V(x)\big).
```

Later corrections are the $d$ of later states, multiplied by $\gamma$ and by the average trace weights. Collect these factors in a matrix $M$. The total correction is $d+\gamma Md+\gamma^2M^2d+\dots=(I-\gamma M)^{-1}d$. The weights $c$ are at most $\pi/\mu$, so no row of $M$ adds to more than 1, and the sum converges. The matrix $(I-\gamma M)^{-1}$ can be inverted, so the total correction is zero exactly when $d=0$.

*Which value function makes the correction zero?* Use $\mu\min(\bar\rho,\pi/\mu)=\min(\bar\rho\mu,\pi)$. Divide $d(x)=0$ by the sum of these weights over the actions. They become the probabilities of the policy $\pi_{\bar\rho}$, and the equation reads $`V(x)=\sum_a\pi_{\bar\rho}(a\mid x)(r+\gamma\mathbb{E}[V(x')])`$. This is the Bellman equation of $\pi_{\bar\rho}$, and it has one solution.

*And the other limit?* $\bar c$ appears only in $M$. It changes how fast corrections travel, and not where they vanish.

**Exercise 152.10.** Derive the pseudo-count formula from $\rho_n=\hat N/\hat n$ and $`\rho'_n=(\hat N+1)/(\hat n+1)`$, and show that it returns $N+\tfrac12$ for the Krichevsky–Trofimov estimator over $K$ symbols.

*Solution.* The first equation gives $\hat N=\rho_n\hat n$. Put this into the second: $`\rho'_n\hat n+\rho'_n=\rho_n\hat n+1`$. So $`\hat n=(1-\rho'_n)/(\rho'_n-\rho_n)`$, and $\hat N$ is $\rho_n$ times this.

The Krichevsky–Trofimov estimator starts every one of the $K$ counts at one half. So it gives $\rho_n=(N+\frac12)/(n+\frac K2)$, and after one more observation of the same symbol $`\rho'_n=(N+\frac32)/(n+1+\frac K2)`$. One can insert these and simplify, but there is a shorter way. Set $\hat N=N+\frac12$ and $\hat n=n+\frac K2$. Then $\rho_n=\hat N/\hat n$ and $`\rho'_n=(\hat N+1)/(\hat n+1)`$, which are the two equations that define the pseudo-count. They have only one solution for $`\rho'_n>\rho_n`$, so this is it. The count is the true one plus the half with which the estimator started.

**Exercise 152.11.** In the linear self-predictive model, show that $d(\Phi^\top\Phi)/dt=0$ under the stop-gradient dynamics with an optimal predictor, and compute $d(\Phi^\top\Phi)/dt$ when gradients flow through the target.

*Solution.* Let $E=\Phi W-P\Phi$ be the error. The best predictor makes it perpendicular to the columns of $\Phi$, so $\Phi^\top E=0$.

*With the target held fixed.* The representation moves by $\dot\Phi=-EW^\top$. So $\Phi^\top\dot\Phi=-(\Phi^\top E)W^\top=0$. The derivative of $\Phi^\top\Phi$ is $\Phi^\top\dot\Phi$ plus its transpose, and both are zero.

*With the gradient through the target.* The loss $\frac12\Vert E\Vert^2$ also depends on $\Phi$ through $-P\Phi$. This part adds $+P^\top E$ to $\dot\Phi$. Now $\Phi^\top\dot\Phi=\Phi^\top P^\top E=(P\Phi)^\top E$. The best prediction $\Phi W$ is the projection of $P\Phi$ onto the columns of $\Phi$, written $\Pi_\Phi P\Phi$. So $E=-(I-\Pi_\Phi)P\Phi$, and

```math
\frac{d}{dt}\Phi^\top\Phi=-2(P\Phi)^\top(I-\Pi_\Phi)(P\Phi).
```

A projection satisfies $(I-\Pi_\Phi)^\top(I-\Pi_\Phi)=I-\Pi_\Phi$. With $B=(I-\Pi_\Phi)P\Phi$, the right side is therefore $-2B^\top B$. For any vector $u$, $-2u^\top B^\top Bu=-2\Vert Bu\Vert^2\le0$. So the length $\Vert\Phi u\Vert$ can only shrink or stay the same.

**Exercise 152.12.** Using the identities in the section on KL penalties, compute the expected gradient of $\beta k_3$ as a loss when $\pi_{\mathrm{ref}}$ is uniform over $K$ tokens, and say what it does to a policy that has collapsed onto one token.

*Solution.* The text showed that the average gradient of $k_3$, with the samples held fixed, is that of the KL divergence with exchanged arguments:

```math
\nabla\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta)=-\sum_a\pi_{\mathrm{ref}}(a)\nabla\log\pi_\theta(a).
```

For a softmax, the derivative of $\log\pi_\theta(a)$ with respect to logit $b$ is $\mathbb{1}[a=b]-\pi_\theta(b)$. With $\pi_{\mathrm{ref}}(a)=1/K$, the sum gives $\pi_\theta(b)-1/K$. The loss is multiplied by $\beta$, so its gradient is $\beta(\pi_\theta(b)-1/K)$.

Gradient descent moves each logit by a multiple of $1/K-\pi_\theta(b)$. Take $K=4$ and a policy with nearly all probability on the first token. Its logit falls with strength about $0.75\beta$, and the other three rise with strength about $0.25\beta$ each. So this term pulls a collapsed policy back to all four tokens.

The other direction, $`\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})`$, has the gradient $`\pi_\theta(b)\big(\log(\pi_\theta(b)K)-\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})\big)`$. Its factor $\pi_\theta(b)$ is almost zero for the neglected tokens, so it hardly lifts them.

**Exercise 152.13.** For the rectified-flow interpolation, prove $\mathbb{E}[\varepsilon\mid x_t]=x_t+(1-t)v(x_t,t)$ and deduce the score.

*Solution.* The interpolation is $x_t=(1-t)x_0+t\varepsilon$. Average both sides over all pairs $(x_0,\varepsilon)$ that lead to the same $x_t$. The left side is known, so

```math
x_t=(1-t)\mathbb{E}[x_0\mid x_t]+t\thinspace\mathbb{E}[\varepsilon\mid x_t].
```

The velocity is the average of $\varepsilon-x_0$, so $\mathbb{E}[x_0\mid x_t]=\mathbb{E}[\varepsilon\mid x_t]-v$. Insert this. The two terms with $\mathbb{E}[\varepsilon\mid x_t]$ have the weights $1-t$ and $t$, which add to 1: $x_t=\mathbb{E}[\varepsilon\mid x_t]-(1-t)v$. This is the first claim.

*The score.* For a known $x_0$, $x_t$ is normal with mean $(1-t)x_0$ and variance $t^2$ in each coordinate. The derivative of its log-density is $-(x_t-(1-t)x_0)/t^2=-t\varepsilon/t^2=-\varepsilon/t$. The score of the mixture over all $x_0$ is the average of these derivatives, given $x_t$ (Tweedie's formula, Chapter 24). So $\nabla\log p_t(x)=-\mathbb{E}[\varepsilon\mid x_t=x]/t=-(x+(1-t)v)/t$ for $t>0$.

**Exercise 152.14.** A CMDP has one state, actions with rewards $(1,0)$ and costs $(1,0)$, and bound $d=0.3$. Find the optimal policy, the optimal multiplier, and show that no deterministic policy is optimal.

*Solution.* Choose the first action with probability $p$. Both the reward and the cost are then $p$. The largest allowed value is $p=0.3$, with reward $0.3$. There are only two deterministic policies. The first action always costs 1, which is not allowed. The second action always costs nothing and earns nothing. So no deterministic policy reaches $0.3$.

*The price.* The Lagrangian is $p-\lambda(p-0.3)=p(1-\lambda)+0.3\lambda$. For $\lambda<1$ it is largest at $p=1$, and for $\lambda>1$ at $p=0$. Only for $\lambda=1$ can $p=0.3$ be a maximum, and then every $p$ is one. So $`\lambda^*=1`$, and it is the limit that selects $p=0.3$. This also explains why simple training swings: a price slightly below 1 pushes the policy toward always, and a price slightly above 1 toward never.

**Exercise 152.15.** A visual navigation policy receives reward 1 on the last recorded step of a rollout. The critic predicts 4 at the current observation and 6 at the observation just after the action, before a reset. Use a discount of 0.9. Compare the advantage target when the episode truly ends, when a time limit interrupts it, and when training mistakenly uses the value 10 from the reset observation. The recorded fragment has no later reward errors from this episode. What would each target teach the policy?

*Solution.* The fragment has one step, so the advantage is the one-step error: reward plus discounted next value minus the present value.

*A true end.* Nothing follows, so the next value is 0 and the advantage is $1-4=-3$. The episode was worth less than expected.

*A time limit.* The recording stopped, and the task could have gone on. Use the value of the last image before the reset: $1+0.9\cdot6-4=2.4$. The step was better than expected.

*The mistake.* The value 10 belongs to the first image of the next episode, which this action did not cause. It gives $1+0.9\cdot10-4=6$, too large by $3.6$. The policy would learn to like actions that happen just before a time limit.

Treating the time limit as a true end is wrong in the other direction. It gives $-3$ where $2.4$ is right, so a good action would be made less likely. Test the environment for both cases, and keep the last image available even if the simulator starts the next episode at once.

```python
from fractions import Fraction

discount = Fraction(9, 10)
reward, current_value = 1, 4
terminal = reward - current_value
timeout = reward + discount * 6 - current_value
reset_bug = reward + discount * 10 - current_value
assert terminal == -3
assert timeout == Fraction(12, 5)
assert reset_bug == 6 and reset_bug - timeout == Fraction(18, 5)
```

### More practice, from easy to hard

The first exercises check one idea each. The later ones combine several, as a longer interview does. Several are built on questions in public collections: the role of the KL term, comparing GRPO with PPO, sparse and dense rewards, training agents over long tasks, and debugging a GRPO loop ([PracHub](https://prachub.com/resources/llm-post-training-interview-questions-sft-dpo-ppo-and-grpo-trade-offs), which says that some of its questions come from candidates' reports); and importance sampling, clipping, group size and asynchronous training ([a study guide by J. Zhang](https://jxzhangjhu.github.io/blog/2026/everything-about-rl-and-agentic-rl/), which does not claim that they were asked). We could not check the reports, so take both as a guide to typical topics.

**Exercise 152.16 (easy).** An episode gives the rewards $0,0,1$ and ends. What is the return from the first step with $\gamma=0.9$? And if the reward 1 came at the first step?

*Solution.* $0+0.9\cdot0+0.81\cdot1=0.81$, and in the second case $1$. The discount makes the agent prefer the earlier reward.

**Exercise 152.17 (easy).** A critic says $V(s)=2$ and $V(s')=3$. The reward is $0.5$ and $\gamma=0.9$. Compute the TD error, and the new value of $V(s)$ with learning rate $0.1$. What if $s'$ is a real end?

*Solution.* $\delta=0.5+0.9\cdot3-2=1.2$, so the new value is $2+0.1\cdot1.2=2.12$. At a real end nothing follows: $\delta=0.5-2=-1.5$, and the new value is $1.85$.

**Exercise 152.18 (easy).** With $\epsilon=0.2$, compute the clipped PPO objective for the pairs $(r,\hat A)=(1.3,1),(0.7,1),(0.7,-1)$. Where is the gradient with respect to $r$ zero?

*Solution.* For $(1.3,1)$: $\min(1.3,1.2)=1.2$, clipped, gradient zero. A good action has already become likely enough. For $(0.7,1)$: $\min(0.7,0.8)=0.7$, gradient 1. A good action has become less likely, and this is corrected. For $(0.7,-1)$: $\min(-0.7,-0.8)=-0.8$, clipped, gradient zero. A bad action has already become unlikely enough.

**Exercise 152.19 (easy).** Four answers to one question have the rewards $1,1,1,0$. Compute the GRPO advantages. What are they for $1,1,1,1$?

*Solution.* The mean is $0.75$ and the standard deviation $\sqrt{0.75\cdot0.25}=0.433$. A right answer gets $0.25/0.433=0.577$ and the wrong one $-0.75/0.433=-1.732$. The one failure is the most informative answer. For four successes all differences are zero, so nothing is learned, and the code must not divide by zero.

**Exercise 152.20 (easy).** A policy copied from a teacher makes a mistake in 1 percent of its steps. What is the probability of 100 steps without a mistake? How does predicting chunks of 10 steps, each with an error of 2 percent, change this?

*Solution.* $0.99^{100}=0.366$. With chunks there are 10 decisions: $0.98^{10}=0.817$. Fewer decisions leave fewer chances for an error. The robot reacts to new images only once per chunk.

**Exercise 152.21 (easy).** One answer is right with probability $0.1$. Compute pass@1, pass@8 and the probability that all of 8 answers are right. Which describes ability, and which reliability?

*Solution.* pass@1 is $0.1$, and pass@8 is $1-0.9^8=0.570$. All eight are right with probability $10^{-8}$. The second describes what the model can find with several tries, the third whether one can depend on it.

**Exercise 152.22 (medium).** A robot in a corridor has distance 3 to the goal. It moves to distance 2, back to 3, to 2, 1 and 0. Compute the total shaping reward for (a) $+1$ whenever it gets closer, and (b) the potential $\psi=-\text{distance}$ with $\gamma=1$. Compare with the direct path.

*Solution.* The moves are closer, away, closer, closer, closer. (a) pays 4, and the direct path only 3, so the detour is rewarded. (b) pays $+1,-1,+1,+1,+1$, a total of 3, and the direct path pays 3. In general the total is $\psi(\text{end})-\psi(\text{start})=0-(-3)=3$.

**Exercise 152.23 (medium).** "Why does the clipped token teach nothing in PPO, and what does CISPO change?" Show it for one token with $\hat A=1$, $r=1.5$ and $\epsilon=0.2$, and a CISPO limit of 2. Repeat for $r=5$.

*Solution.* The gradient of $r\hat A$ with respect to the parameters is $r\hat A\nabla\log\pi_\theta$, since $\nabla r=r\nabla\log\pi_\theta$. In PPO, for $r=1.5$ the minimum selects the constant $1.2$, whose gradient is 0. The same holds for $r=5$. CISPO uses $\min(r,2)\hat A\nabla\log\pi_\theta$, with the factor held as a number: $1.5\nabla\log\pi_\theta$ and $2\nabla\log\pi_\theta$. The token still teaches, with bounded weight. The price is that the pressure no longer stops when the token has already moved, so the size of the updates must be limited in another way, for example by fewer steps per batch.

**Exercise 152.24 (medium).** Rewards are changed from $R$ to $R+5$ for all answers. What happens to REINFORCE without a baseline, and to GRPO? What if rewards are multiplied by 10?

*Solution.* In GRPO the mean also rises by 5, so the advantages do not change. In REINFORCE without a baseline the average gradient does not change either, because $\mathbb{E}[5\nabla\log\pi_\theta]=0$, but each sample is noisier. Multiplying by 10 leaves GRPO's advantages unchanged, since the standard deviation grows by the same factor. It makes the gradient of REINFORCE ten times longer. This is why only differences between rewards matter in a group. It also means that GRPO cannot see that one question is worth more than another.

**Exercise 152.25 (medium).** A GRPO loop on a chart task shows after 200 updates: training reward 0.35 to 0.80, share of informative groups 0.9 to 0.25, entropy 1.8 to 0.1, reward on kept-aside charts 0.34 to 0.36. Give two explanations and one test for each.

*Solution.* First explanation: the model has learned the training questions. The answers became certain, most groups are all right, and nothing carries over. Test: ask the training questions with changed numbers in the charts. If success falls to the level of the kept-aside set, it had memorised. Second explanation: the model exploits the checking program with a fixed form of answer. Test: let a person or a stricter program mark 100 training answers that got the reward 1. If many are wrong, repair the program first. In both cases more updates will not help, since only one group in four still teaches anything.

**Exercise 152.26 (medium).** One step of a policy for a stretched robot is modelled as a choice between a safe action (always reward 1) and a risky one (reward 3 with probability 0.5, otherwise $-1$). What are the means? Which one does a policy choose that looks at the 10 percent quantile? What does this say about distributional critics?

*Solution.* Both means are 1. The 10 percent quantile is 1 for the safe action and $-1$ for the risky one, so the cautious policy chooses the safe action. A critic that predicts only the mean cannot tell the actions apart. A distributional one can, and the choice of the measure of risk is then a design decision.

**Exercise 152.27 (medium).** A system has 512 actors, each at 40 steps per second. The learner makes 10 updates per second with batches of 512 transitions. How often is each transition used on average? What is the staleness if an actor collects 80 steps before sending them?

*Solution.* Collection gives $512\cdot40=20{,}480$ transitions per second, and the learner uses $5{,}120$. Each is used $0.25$ times, so three quarters are never seen. Collecting 80 steps takes 2 seconds. In this time the learner makes 20 updates, so the first step of a fragment is at least 20 versions old. That is a lot. Send shorter fragments, use larger batches with fewer updates, and correct with V-trace.

**Exercise 152.28 (hard).** Prove that potential-based shaping does not change which action is best, using action values. What happens if the potential at the end state is not zero?

*Solution.* From state $s$ and action $a$, the total discounted shaping reward until the end is $\gamma^T\psi(s_T)-\psi(s)$. With $\psi=0$ at end states it is $-\psi(s)$ for any later behaviour. So the shaped action value is $\tilde Q(s,a)=Q(s,a)-\psi(s)$ for every policy. The subtracted term does not depend on $a$, so the order of actions in each state is the same, and so is the best one. For endless tasks with $\gamma<1$ and a bounded potential, $\gamma^T\psi(s_T)$ goes to 0 and the result also holds. If $\psi(s_T)\ne0$, the term $\gamma^T\psi(s_T)$ remains. It depends on where and when the episode ends, which the agent controls, so the best policy can change.

**Exercise 152.29 (hard).** Behaviour policy $\mu=(0.8,0.2)$, current policy $\pi=(0.2,0.8)$, one state, rewards $(0,1)$, and each episode ends after one step. Compute (a) the true value of $\pi$, (b) the V-trace result with $\bar\rho=1$, (c) the result with no limit, and (d) the largest ratio.

*Solution.* (a) $0.8$. (b) The weights are $\min(0.8,0.2)=0.2$ and $\min(0.2,0.8)=0.2$, so the evaluated policy is $(0.5,0.5)$ with value $0.5$. (c) The weights are $\pi$, so the value is $0.8$. (d) $0.8/0.2=4$. The limit reduces the largest weight from 4 to 1 and introduces an error of $0.3$.

**Exercise 152.30 (hard).** Someone claims: "The average of the importance ratio over our 256-token answers is 0.7, so the samples come from a wrong policy." With independent token log-ratios of standard deviation $0.1$ and an average token ratio of 1, what are the average, the median and the standard deviation of the answer's ratio? What do you reply?

*Solution.* The variance of the logarithm is $256\cdot0.01=2.56$, a standard deviation of $1.6$. For the token ratio to have average 1, its logarithm has average $-0.01/2$, so the total has average $-1.28$. The median ratio is $e^{-1.28}=0.278$, the average is 1, and the standard deviation is $\sqrt{e^{2.56}-1}=3.45$. Most answers have a small ratio, and rare large ones bring the average to 1. With 100 answers the standard error is about $0.35$, and the distribution is so uneven that averages below 1 are common. So $0.7$ is no proof of an error. The better test compares the probabilities of single tokens from both programs, which are far less noisy.

**Exercise 152.31 (hard).** A generator makes one number in a single step, $x\sim\mathcal N(m,\sigma^2)$ with $m=0$, $\sigma=1$, and the reward is $-(x-2)^2$. Compute the expected reward as a function of $m$, its gradient, and the REINFORCE estimate from the single sample $x=1$ with the baseline equal to the expected reward. What happens to the estimate for small $\sigma$?

*Solution.* With $x=m+\sigma\xi$, the average of $(x-2)^2$ is $(m-2)^2+\sigma^2$. So $J(m)=-(m-2)^2-\sigma^2$, which is $-5$ at $m=0$, and $J'(m)=-2(m-2)=4$. For $x=1$ the reward is $-1$, the advantage $-1-(-5)=4$, and $(x-m)/\sigma^2=1$, so the estimate is $4$. That it is exactly right is a coincidence of this sample. For small $\sigma$, the advantage is about $4\sigma\xi$, and it is multiplied by $\xi/\sigma$. The product $4\xi^2$ has average 4 and standard deviation $4\sqrt2=5.7$, whatever $\sigma$ is. With the baseline the noise does not explode. Without it the term $-4\xi/\sigma$ is added, and it does.

**Exercise 152.32 (hard, design).** "Design the post-training of a model with 7 billion parameters that answers questions about technical drawings. You have 2,000 checked questions and 50,000 unchecked drawings." Outline a plan in the order in which you would carry it out.

*Solution.* *Measure first.* Set aside 400 checked questions, separated by project so that similar drawings do not fall on both sides. Measure the present model, and sort its failures into reading, locating and reasoning. *Supervised step.* If the model cannot follow the answer format or misreads symbols, train on examples first. Reinforcement learning only strengthens what the model sometimes does. *Choose questions.* Sample eight answers for each of the 1,600 remaining questions. Those with a success rate between about 10 and 90 percent are useful now, since at 10 percent a group is informative 57 percent of the time. *Reward.* A program compares numbers with units and tolerance. It reads only the last answer, so that listing many does not help. *Train* with groups of eight, a KL limit, and a shadow marking by people of 100 answers per day. *More data.* Generate drawings by a program, which gives the true answers for free. Check on real drawings that this helps. The 50,000 unchecked drawings can improve the image encoder, or give questions for which people check only the final answer. *Decide.* Compare with the supervised model on the 400 questions, paired. For 400 questions at 70 percent the half-width of the interval is about $4.5$ points. A smaller gain cannot be shown with this set for either model alone. The paired comparison can do better if the two models agree on most questions. *Risks to name.* The model may ignore the drawing: repeat the test with drawings exchanged.

### Check the small calculations of this chapter

The following script repeats the hand calculations. It stops with an error if one of them is wrong.

```python
import itertools
import math

import numpy as np


def check_hand_numbers():
    ok = lambda a, b, tol: np.testing.assert_allclose(a, b, rtol=0, atol=tol)
    log, exp, sqrt = math.log, math.exp, math.sqrt
    kl = lambda q, p: sum(a * log(a / b) for a, b in zip(q, p))

    # Vocabulary: return, advantage, temporal difference, overestimation, ratios.
    ok(0.9**2 * 1, 0.81, 1e-12)
    ok(1 / (1 - 0.9), 10, 1e-9)
    ok(0.6 * 0.4 + 0.4 * (-0.6), 0, 1e-12)
    ok(0.5 + 0.1 * (0.9 * 0.7 - 0.5), 0.513, 1e-12)
    ok(np.mean([max(e) for e in itertools.product([-1, 1], repeat=2)]), 0.5, 1e-12)
    ok(0.5 * 1.2 * 1 + 0.5 * 0.8 * 0, 0.6, 1e-12)
    chance, score, reward = np.array([0.6, 0.4]), np.array([0.4, -0.6]), np.array([1, 0])
    for baseline, variance in [(0, 0.0384), (0.6, 0.0096)]:
        sample = (reward - baseline) * score
        ok(chance @ sample, 0.24, 1e-12)
        ok(chance @ sample**2 - 0.24**2, variance, 1e-12)
    clip = lambda r, a: min(r * a, min(max(r, 0.8), 1.2) * a)
    ok([clip(1.1, 2), clip(1.5, 2), clip(1.5, -2)], [2.2, 2.4, -3.0], 1e-12)
    ok(kl([0.5, 0.5], [0.6, 0.4]), 0.0204, 5e-5)
    ok(0.99**200, 0.134, 5e-4)
    assert 84 * 84 == 7056 and 2 * 4 * 7056 == 56448

    # Augmentation and bisimulation.
    shifted = np.array([0.4, 0.8])
    ok([np.mean((shifted - 0.5)**2), (shifted.mean() - 0.5)**2, shifted.var()],
       [0.05, 0.01, 0.04], 1e-12)
    ok([abs(1 - 0.7), 0.9 * 0.3], [0.3, 0.27], 1e-12)
    ok(sqrt((1 - 4)**2 + (2 - 6)**2), 5, 1e-12)
    ok([1 / (1 - 0.99), 1 / (1 - 0.99 * 0.5)], [100, 1.98], 1e-2)

    # Plasticity.
    output = np.array([4, 0.01, 2, 2])
    ok(output / output.mean(), [2.0, 0.005, 1.0, 1.0], 3e-3)
    ok(exp(-(0.75 * log(0.75) + 0.25 * log(0.25))), 1.75, 5e-3)
    ok(0.8 * 5 + 0.2 * (-0.2), 3.96, 1e-12)

    # World models.
    ok([1.2**15, 1.2**50 / 1000], [15.4, 9.1], 5e-2)
    ok([log(2.5), (log(1) + log(4)) / 2], [0.92, 0.69], 5e-3)
    ok([kl([0.9, 0.1], [0.5, 0.5]), kl([0.9, 0.1], [0.8, 0.2])], [0.368, 0.037], 5e-4)
    ok([log(1.2), log(1001)], [0.182, 6.91], 5e-3)
    ok([log(1001) / 2, exp(log(1001) / 2) - 1], [3.45, 30.6], 5e-2)
    last = 1 + 0.9 * 0.4
    first = 0.9 * (0.05 * 0.5 + 0.95 * last)
    ok([last, first, 0.05 * 0.45 + 0.95 * 1.224], [1.36, 1.185, 1.185], 5e-4)
    weight = np.exp([1, 2, 3])
    weight /= weight.sum()
    ok(weight, [0.090, 0.245, 0.665], 5e-4)
    ok(weight @ [-1, 0, 1], 0.575, 5e-4)

    # Exploration and distributions of returns.
    ok([sqrt(log(40) / 200), sqrt(log(40) / 800)], [0.136, 0.068], 5e-4)
    before, after = 2 / 10, 3 / 11
    ok(before * (1 - after) / (after - before), 2, 1e-9)
    ok(1 / (9 + 1)**2, 0.01, 1e-12)
    ok(np.mean(np.abs(np.array([0, 2]) - [1, 5])), 2, 1e-12)
    ok(np.mean(np.abs(0.9 * np.array([0, 2]) - 0.9 * np.array([1, 5]))), 1.8, 1e-12)

    # Stable updates and slightly old data.
    ok(2 + 6 / 3, 4, 1e-12)
    ok(2 + 0 + 6**2 * 2 / 3, np.sum((np.array([1, 3, 8]) - 4.0)**2), 1e-9)
    ok(1 - np.var([-2, 2]) / np.var([0, 10]), 0.84, 1e-12)
    ok([-log(1.1), log(1.1)**2 / 2, 0.1 - log(1.1)], [-0.0953, 0.0045, 0.0047], 5e-5)
    p, push = np.array([0.8, 0.2]), np.array([1, -1])
    ok(p @ (np.log(p) * push) - (p @ np.log(p)) * (p @ push), 0.444, 5e-4)
    ok(0.5 * 1 + 0.9 * 0.5 * 1 * 2, 1.4, 1e-12)
    kept = np.minimum([0.5, 0.5], [0.9, 0.1])
    ok(kept / kept.sum(), [0.833, 0.167], 5e-4)
    ok(1.05**100, 131, 0.6)
    ok([sqrt(exp(n * 0.05**2) - 1) for n in (16, 256, 2048)], [0.20, 0.95, 12.9], 5e-2)
    ok([0.05 / sqrt(n) for n in (16, 256, 2048)], [0.012, 0.003, 0.001], 6e-4)

    # Multimodal models.
    marks = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    ok(((marks - marks.mean()) / marks.std())[:2], [1.73, -0.58], 5e-3)
    useful = lambda q, size: 1 - q**size - (1 - q)**size
    ok([useful(0.5, 8), useful(0.1, 8), useful(0.02, 8), useful(0.02, 64)],
       [0.992, 0.570, 0.149, 0.726], 6e-4)
    ok([sqrt(7 / 64), 0.875 / sqrt(7 / 64)], [0.331, 2.65], 5e-3)
    assert 7 * (2 + 2 + 8) + 14 + 14 == 112
    ok((63 * 10 + 100) / (64 * 100), 0.11, 5e-3)
    ok(1 - 0.95**64, 0.96, 5e-3)
    ok((0.4 - 0) / 0.5**2, 1.6, 1e-12)
    ok(0.995**2 + 0.01, 1.00003, 1e-5)
    p, q = np.array([0.5, 0.3, 0.2]), np.array([1, 3, 2])
    advantage = q - p @ q
    ok(advantage, [-0.8, 1.2, 0.2], 1e-12)
    better = p * (advantage > 0)
    ok(better / better.sum() @ advantage, 0.80, 1e-12)
    soft = p * np.exp(advantage)
    ok(soft / soft.sum(), [0.153, 0.680, 0.167], 5e-4)

    # From a problem to a product.
    ok(-np.diff([3, 2, 3, 2]), [1, -1, 1], 1e-12)
    mix = 0.2 / 0.7
    ok([mix, mix + 0.6 * (1 - mix), 0.4 / 0.7, 1 - 0.4 / 0.7], [0.286, 0.714, 0.571, 0.429], 5e-4)
    bytes_used = 10**6 * 2 * 4 * 7056 / 1e9
    ok([bytes_used, 10**6 * 7056 / 1e9, 4 * bytes_used], [56.4, 7.1, 225.8], 5e-2)
    ok((0.5 * 1 + 2 + 3 + 4 + 5 + 0.5 * 6) / 5, 3.5, 1e-12)
    ok(np.mean([a > b for a in (3, 5) for b in (2, 4)]), 0.75, 1e-12)
    ok([4.30 * 0.083 / sqrt(3), 3.18 * 0.083 / sqrt(4)], [0.206, 0.132], 5e-4)
    later = -0.1 + 0.45 * 1
    ok([later, 0.9 + 0.45 * later], [0.35, 1.0575], 1e-12)
    ok([useful(0.02, 8), useful(0.4, 8), 0.8**5], [0.15, 0.98, 0.33], 5e-3)
    assert 2000 * 8 * 20 * 2 == 640000 and 640000 / 4000 == 160
    print("small examples: all hand calculations confirmed")


check_hand_numbers()
```

## Fundamentals and follow-up

### Vision RL and reproducibility

**Fundamentals.** A policy scores 5, 6 and 7 across three independent training seeds. What is its mean score?

**Follow-up.** A candidate learns faster in one simulator but uses twice as many frames per experiment. Specify a sample-efficiency and generalization comparison.

### Worked solutions

**Fundamentals.** The arithmetic mean is $(5+6+7)/3=6$. The individual scores show training variation.

**Follow-up.** Evaluate both agents at matched environment interactions and report compute separately. Use independently trained seeds and evaluate saved checkpoints in the original environment and predeclared visual or dynamics shifts. Compare paired budgets on learning curves, define how curves are aggregated, and derive uncertainty from training seeds rather than treating video frames as independent experiments.

## Further reading

Michael Laskin et al., "Reinforcement learning with augmented data" (NeurIPS 2020); Ilya Kostrikov, Denis Yarats and Rob Fergus, "Image augmentation is all you need: regularizing deep reinforcement learning from pixels" (ICLR 2021); Denis Yarats et al., "Mastering visual continuous control: improved data-augmented reinforcement learning" (ICLR 2022); Michael Laskin, Aravind Srinivas and Pieter Abbeel, "CURL: contrastive unsupervised representations for reinforcement learning" (ICML 2020); Max Schwarzer et al., "Data-efficient reinforcement learning with self-predictive representations" (ICLR 2021) and "Bigger, better, faster: human-level Atari with human-level efficiency" (ICML 2023); Evgenii Nikishin et al., "The primacy bias in deep reinforcement learning" (ICML 2022); Pierluca D'Oro et al., "Sample-efficient reinforcement learning by breaking the replay ratio barrier" (ICLR 2023); Ghada Sokar et al., "The dormant neuron phenomenon in deep reinforcement learning" (ICML 2023); Philip Ball et al., "Efficient online reinforcement learning with offline data" (ICML 2023); Nicklas Hansen et al., "On pre-training for visuo-motor control: revisiting a learning-from-scratch baseline" (ICML 2023); Danijar Hafner et al., "Mastering diverse domains through world models" (DreamerV3, 2023); Nicklas Hansen, Hao Su and Xiaolong Wang, "TD-MPC2: scalable, robust world models for continuous control" (ICLR 2024); Yuri Burda et al., "Exploration by random network distillation" (ICLR 2019); Deepak Pathak et al., "Curiosity-driven exploration by self-supervised prediction" (ICML 2017); Marc Bellemare et al., "Unifying count-based exploration and intrinsic motivation" (NeurIPS 2016); Adrien Ecoffet et al., "First return, then explore" (Nature, 2021); Ian Osband et al., "Deep exploration via bootstrapped DQN" (NeurIPS 2016); Logan Engstrom et al., "Implementation matters in deep policy gradients" (ICLR 2020); Marcin Andrychowicz et al., "What matters in on-policy reinforcement learning? A large-scale empirical study" (ICLR 2021); Shengyi Huang et al., "The 37 implementation details of proximal policy optimization" (ICLR Blog Track, 2022); John Schulman, "Approximating KL divergence" (blog post, 2020); Lasse Espeholt et al., "IMPALA" (ICML 2018); Zhihong Shao et al., "DeepSeekMath" (2024), for GRPO; Qiying Yu et al., "DAPO" (2025); Zichen Liu et al., "Understanding R1-Zero-like training: a critical perspective" (2025); Zhiqing Sun et al., "Aligning large multimodal models with factually augmented RLHF" (2023); Tianyu Yu et al., "RLHF-V" (CVPR 2024); Kevin Black et al., "Training diffusion models with reinforcement learning" (ICLR 2024); Ying Fan et al., "DPOK" (NeurIPS 2023); Bram Wallace et al., "Diffusion model alignment using direct preference optimization" (CVPR 2024); Anthony Brohan et al., "RT-2" (CoRL 2023); Moo Jin Kim et al., "OpenVLA" (CoRL 2024); Kevin Black et al., "π0: a vision-language-action flow model for general robot control" (2024); Shuyan Zhou et al., "WebArena" (ICLR 2024); Tianbao Xie et al., "OSWorld" (NeurIPS 2024 Datasets and Benchmarks); Josh Tobin et al., "Domain randomization for transferring deep neural networks from simulation to the real world" (IROS 2017); OpenAI et al., "Solving Rubik's cube with a robot hand" (2019); Viktor Makoviychuk et al., "Isaac Gym" (NeurIPS 2021 Datasets and Benchmarks); Jiayi Weng et al., "EnvPool" (NeurIPS 2022 Datasets and Benchmarks); Eitan Altman, *Constrained Markov Decision Processes* (1999); Peter Henderson et al., "Deep reinforcement learning that matters" (AAAI 2018); Rishabh Agarwal et al., "Deep reinforcement learning at the edge of the statistical precipice" (NeurIPS 2021); Karl Cobbe et al., "Leveraging procedural generation to benchmark reinforcement learning" (ICML 2020). Chapters 27–31, 36, 50, 91, 93, 94 and 150 develop the underlying topics.

Additional reading for the theory sections: Norm Ferns, Prakash Panangaden and Doina Precup, "Metrics for finite Markov decision processes" (UAI 2004); Amy Zhang et al., "Learning invariant representations for reinforcement learning without reconstruction" (ICLR 2021); Yunhao Tang et al., "Understanding self-predictive learning for reinforcement learning" (ICML 2023); Shibhansh Dohare et al., "Loss of plasticity in deep continual learning" (*Nature* 632, 2024); Jordan Ash and Ryan Adams, "On warm-starting neural network training" (NeurIPS 2020); Aviral Kumar et al., "Implicit under-parameterization inhibits data-efficient deep reinforcement learning" (ICLR 2021); Clare Lyle et al., "Understanding plasticity in neural networks" (ICML 2023); Hojoon Lee et al., "SimBa: simplicity bias for scaling up parameters in deep reinforcement learning" (ICLR 2025); Danijar Hafner et al., "Mastering diverse control tasks through world models" (*Nature*, 2025); Vincent Micheli, Eloi Alonso and François Fleuret, "Transformers are sample-efficient world models" (IRIS, ICLR 2023); Eloi Alonso et al., "Diffusion for world modeling: visual details matter in Atari" (NeurIPS 2024); Tianhe Yu et al., "MOPO: model-based offline policy optimization" (NeurIPS 2020); Alexander Strehl and Michael Littman, "An analysis of model-based interval estimation for Markov decision processes" (JCSS, 2008); Ian Osband, John Aslanides and Albin Cassirer, "Randomized prior functions for deep reinforcement learning" (NeurIPS 2018); Marc Bellemare, Will Dabney and Rémi Munos, "A distributional perspective on reinforcement learning" (ICML 2017); Will Dabney et al., "Distributional reinforcement learning with quantile regression" (AAAI 2018) and "Implicit quantile networks" (ICML 2018); Marc Bellemare, Will Dabney and Mark Rowland, *Distributional Reinforcement Learning* (MIT Press, 2023); Jesse Farebrother et al., "Stop regressing: training value functions via classification for scalable deep RL" (ICML 2024); Rémi Munos et al., "Safe and efficient off-policy reinforcement learning" (Retrace, NeurIPS 2016); Chujie Zheng et al., "Group sequence policy optimization" (arXiv 2507.18071, 2025); Feng Yao et al., on the rollout–training mismatch and truncated importance sampling (2025); Ganqu Cui et al., "The entropy mechanism of reinforcement learning for reasoning language models" (arXiv 2505.22617, 2025); Yang Yue et al., "Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model?" (NeurIPS 2025); Ziyu Liu et al., "Visual-RFT: visual reinforcement fine-tuning" (arXiv 2503.01785, 2025); Jie Liu et al., "Flow-GRPO: training flow matching models via online RL" (NeurIPS 2025); Zeyue Xue et al., "DanceGRPO: unleashing GRPO on visual generation" (arXiv 2505.07818, 2025); Haozhan Li et al., "SimpleVLA-RL: scaling VLA training via reinforcement learning" (ICLR 2026); Jijia Liu et al., "What can RL bring to VLA generalization? An empirical study" (NeurIPS 2025); Physical Intelligence, "π\*0.6: a VLA that learns from experience" (arXiv 2511.14759, 2025); Adam Stooke, Joshua Achiam and Pieter Abbeel, "Responsive safety in reinforcement learning by PID Lagrangian methods" (ICML 2020); the surveys "Reinforced MLLM" (arXiv 2504.21277) and "Reinforcement learning for large model: a survey" (arXiv 2508.08189).
