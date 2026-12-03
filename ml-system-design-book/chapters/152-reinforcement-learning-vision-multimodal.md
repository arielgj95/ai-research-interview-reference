# Reinforcement learning for vision and multimodal systems: stability, exploration, sample efficiency and evaluation at scale

Research-scientist roles in reinforcement learning for vision and multimodal systems ask for a deep understanding of reinforcement-learning algorithms and their optimisation when observations are images, video and text; experience running large online experiments; the ability to improve a domain's decisions with measurable gains; end-to-end pipelines from simulation to deployment; robust evaluation; fluency in PyTorch; and a research record at the main machine-learning and computer-vision venues. The foundations are in earlier chapters: Markov decision processes and temporal-difference learning (Chapter 27), value-based control and DQN (Chapter 28), policy gradients, trust regions and PPO (Chapter 29), continuous control, offline, imitation and model-based learning including MuZero (Chapter 30), bandits and exploration (Chapter 31), preference optimisation and reinforcement learning with verifiable rewards (Chapter 36), convolutional networks and vision (Chapters 14 and 50), representation learning (Chapter 25), multimodal models (Chapter 26), post-training systems (Chapter 91), multimodal generation (Chapter 93), robotics and autonomous driving (Chapter 94), and from-scratch implementations of Q-learning and REINFORCE (Chapter 150). This chapter covers what those chapters leave out and what the role description emphasises: why learning from pixels changes reinforcement learning, augmentation and self-supervised objectives for visual control, the levers of sample efficiency, world models, exploration in high-dimensional observation spaces, the practical stabilisation of policy optimisation, reinforcement learning applied to vision-language models, diffusion models and vision-language-action models, end-to-end pipelines, statistically sound evaluation, PyTorch engineering for reinforcement learning, and how a research record is presented and turned into practical systems. The main text derives the results that specialist interviews probe: augmentation as a penalty on non-invariance, bisimulation metrics and why self-predictive objectives do not collapse; the mechanisms of plasticity loss; the world-model evidence lower bound, $\lambda$-returns and model exploitation; pseudo-counts and random network distillation as uncertainty; distributional Bellman operators and quantile regression; which divergence a KL penalty actually minimises and why entropy collapses; the fixed points of V-trace and Retrace; importance ratios for sequence policies and the rollout–training mismatch; the full GRPO objective and the sharpening of pass@k; the conversion of flow samplers into stochastic policies; advantage-conditioned improvement for vision-language-action models; constrained MDPs; and seed planning. Each derivation is checked by a laboratory, and the chapter ends with the research frontier of 2025–2026.

The requirement-by-requirement map is as follows. *Large-scale reinforcement-learning experiments in multimodal and vision-centric systems, including online environments* are treated in the sections on visual reinforcement learning, multimodal foundation models, and pipelines, and in the worked design. *Measurable gains in domain-specific decision-making* is the section on framing decision problems and the evaluation section. *Algorithms and optimisation for vision and multimodal learning* runs through the whole chapter, with Chapters 27–31 and 36 for the underlying theory. *Policy stability, exploration strategies, sample efficiency and optimisation in high-dimensional environments* each have a section. *PyTorch and modern frameworks* has a section here and Chapters 47, 149 and 150. *End-to-end pipelines covering simulation, training, evaluation and deployment* has a section and the worked design. *Fundamental challenges (sample inefficiency, the exploration–exploitation trade-off, instability)* are the subjects of three sections. *Robust evaluation frameworks* is the evaluation section and the laboratory. *Research record, publications, and translating research into practice* is the section on research practice and Chapters 62 and 146. Degrees and publications themselves are credentials, not topics; what can be prepared is the ability to discuss one's own research rigorously, which is what interviews test.

```python
import math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(4)
```

## Why pixels change the problem

In state-based reinforcement learning the agent observes a compact vector (joint angles, positions, velocities) whose components are already the variables the dynamics depend on. From pixels, the agent receives tens of thousands of correlated intensities and must learn a representation in which the relevant variables are recoverable, at the same time as it learns values and a policy. Four difficulties follow, and each motivates a family of techniques.

**The learning signal for the representation is weak and non-stationary.** In a supervised task every image comes with a label. In reinforcement learning, the encoder is trained only through the value or policy loss, whose targets are bootstrapped estimates that change as the policy changes, and whose information content per sample is small (a scalar reward, often zero). A large convolutional encoder trained from this signal alone overfits the few states seen early in training and generalises poorly to nearby images; this is the main reason pixel-based agents historically needed tens of millions of frames where state-based agents needed far fewer. Data augmentation, auxiliary self-supervised objectives, pretrained encoders and world models are all ways to give the encoder more signal or better inductive bias.

**Single images do not determine the state.** A frame shows positions, not velocities; a camera view hides occluded objects. The process is partially observable, so the agent must integrate information over time, by stacking the last few frames (the DQN convention of four frames), by a recurrent network or transformer over the history, or by the latent state of a world model. Frame stacking is cheap and handles velocities; memory over longer spans needs recurrence or attention.

**The deadly triad is sharper.** Function approximation, bootstrapping and off-policy learning together can diverge (Chapter 28). A high-capacity encoder makes the approximation more flexible and the generalisation between states less predictable, so a value update at one image changes estimates at visually similar but dynamically different images. The stabilisers of value-based learning (target networks, double estimators, n-step returns, normalisation layers in critics) matter more from pixels.

**Compute and memory dominate.** Rendering, encoding and storing images makes each environment step expensive: a replay buffer of a million 84 by 84 four-frame transitions holds 56 GB if observations and next observations are stored naively as bytes, 7 GB if each frame is stored once and stacks are reconstructed by index, and 226 GB as 32-bit floats (laboratory item 9). Simulator throughput, data movement between CPU and GPU, and the cost of the encoder's forward pass for acting decide how many experiments a team can run, which in turn decides how much it can learn.

## Data augmentation and self-supervised objectives

The most effective single technique for sample-efficient control from pixels turned out to be the simplest. **RAD** (Laskin et al., 2020) applied image augmentations to the observations sampled from the replay buffer and found that random cropping alone made SAC and PPO from pixels competitive with methods that used much more machinery. **DrQ** (Kostrikov, Yarats and Fergus, 2021) used random shifts (pad the image by a few pixels by replicating the border, then crop back to the original size at a random offset) and also averaged the Q-value targets over several augmentations, interpreting augmentation as a regulariser that enforces approximately equal values for images that differ by small translations. **DrQ-v2** (Yarats et al., 2022) replaced SAC by a DDPG-style actor-critic with n-step returns and a scheduled exploration noise, and solved pixel-based humanoid locomotion in the DeepMind Control Suite, which earlier model-free pixel methods had not. The augmentation works because, for many control tasks, the optimal value is nearly invariant to small translations of the camera image, and a convolutional encoder followed by a fully connected layer is not translation invariant by construction; augmentation supplies the invariance as data, and in doing so multiplies the effective number of distinct training images.

The laboratory's random-shift function replicate-pads by three pixels and crops at an independent random offset per image, and checks that the result is a pure translation of the content. The test case places one bright pixel and verifies that it moves by the sampled offset.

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

To see the effect in a setting small enough to run on a CPU in a minute, the laboratory uses a **contextual bandit with pixel observations**: each episode shows a 24 by 24 noisy image containing one of four shapes (a horizontal bar, a vertical bar, a plus sign, a hollow square) at a random position, and the agent receives reward 1 if its action names the shape. This is a one-step decision problem, so it isolates the representation and exploration aspects of visual reinforcement learning from credit assignment over time; it is a demonstration of the mechanism, not a benchmark. The agent is a small convolutional Q-network with a fully connected head (not translation invariant by construction), trained by epsilon-greedy exploration (epsilon decreasing from 1 to 0.1 over 250 interactions) and one gradient step on a replay batch of 32 after each interaction, with or without random shifts applied to the batch. After 500 interactions, the greedy policy's success rate on 1,000 fresh images is evaluated, for ten seeds per condition.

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

Without augmentation, the greedy success rate after 500 interactions is $0.311$ on average over ten seeds (chance is $0.25$); with random shifts it is $0.697$, and the augmented agent is better on every seed. The sample-efficiency curve below, with three seeds per point, shows that the unaugmented agent is not incapable but slow: it reaches $0.400$, $0.531$ and $0.761$ after 1,000, 2,000 and 4,000 interactions, while the augmented agent reaches $0.943$, $0.994$ and $0.997$. In this task augmentation buys more than a fourfold reduction in interactions for a given success rate. The size of the effect is a property of this deliberately translation-dominated task; on standard benchmarks the gains reported for augmentation are large but task dependent, and augmentations that destroy task-relevant information (a crop that removes the object, a colour change when colour matters, a shift when absolute position matters) hurt.

```python
r = np.random.default_rng(1)
m3 = [shift[r.choice(10, 3, False)].mean() for _ in range(20000)]
print("3-seed estimates of the augmented mean: 2.5-97.5%% range [%.3f, %.3f]" % tuple(np.percentile(m3, [2.5, 97.5])))
for steps in (1000, 2000, 4000):
    print("%5d interactions: no augmentation %.3f, random shift %.3f" % (steps,
          np.mean([train(s, False, steps=steps) for s in range(3)]), np.mean([train(s, True, steps=steps) for s in range(3)])))
```

The first line of that block also measures something that matters for research practice: drawing three of the ten augmented runs at random gives estimates of the mean ranging from $0.599$ to $0.785$ (central 95 percent), a spread of almost 20 points from seed variation alone, in a task with no environment stochasticity beyond image sampling.

**Self-supervised auxiliary objectives** give the encoder a training signal that does not depend on reward. **CURL** (Laskin, Srinivas and Abbeel, 2020) trains the encoder with a contrastive loss that makes two augmentations of the same observation close and different observations far apart in embedding space, using a momentum-averaged key encoder; later comparisons found that much of its benefit could be obtained from the augmentation alone. **SPR** (Schwarzer et al., 2021) trains a latent transition model to predict the agent's own future latent representations several steps ahead, with targets from an exponential-moving-average encoder, which forces the representation to encode what the dynamics need; it substantially improved results on the Atari 100k benchmark (100,000 agent steps, about two hours of game play). Earlier, UNREAL (Jaderberg et al., 2017) showed the value of auxiliary control and reward-prediction tasks. Reconstruction objectives (autoencoders on observations) also help but spend capacity on visual detail irrelevant to control.

**Pretrained visual representations** are the other source of signal: encoders trained on large image or video corpora (for example R3M, trained on egocentric human video with time-contrastive and language-alignment objectives, or masked-autoencoder encoders trained on manipulation-relevant images), frozen or fine-tuned for control. Results have been mixed: pretrained encoders help when in-domain data are very scarce and the visual domain matches, but a careful study (Hansen et al., 2023) found that a well-tuned learning-from-scratch baseline with augmentation was competitive with frozen pretrained representations on several manipulation and locomotion benchmarks. The safe conclusion is that pretrained representations are a strong prior to test, not a guaranteed improvement, and that comparisons must give the from-scratch baseline the same tuning effort.

### Why augmentation, bisimulation and self-prediction work

The three families above can be analysed more precisely than "they add signal", and the analysis predicts when each fails.

**Augmentation as a penalty on non-invariance.** Let $g$ be a random image transformation drawn from a distribution $\nu$ (a shift of up to four pixels, say), and write $\bar Q(x,a)=\mathbb{E}_{g\sim\nu}[Q(gx,a)]$ for the average of the network's prediction over the transformations of an image $x$. For a fixed regression target $y$, expanding the square around this average gives

$$
\mathbb{E}_{g}\left[(Q(gx,a)-y)^2\right]=(\bar Q(x,a)-y)^2+\mathrm{Var}_{g}\left[Q(gx,a)\right],
$$

because the cross term has zero mean. Training on augmented images therefore fits the orbit-averaged prediction to the target and, in addition, penalises the variance of the prediction across transformations of the same image. If the optimal value is invariant, $Q^*(gx,a)=Q^*(x,a)$, the penalty removes only variation that the true function does not have, which is a correct inductive bias; if the value depends on what the transformation changes (absolute position in a task where position matters, colour in a task where colour matters), the penalty biases the critic toward a function that ignores task-relevant information, which is the failure observed empirically. DrQ also averages the bootstrap target over $K$ augmentations of the next observation, $y=r+\gamma K^{-1}\sum_{k}V(g_kx')$; when the deviations $V(g_kx')-\bar V(x')$ are independent across draws, this divides the target's augmentation-induced variance by $K$, which matters because target noise in temporal-difference learning is propagated through every later bootstrap.

**Bisimulation: the representation that keeps exactly what value needs.** Two states are *bisimilar* when, for every action, they give the same immediate reward and their transition distributions agree on classes of bisimilar states; such states have equal optimal values, so a representation may merge them without loss. Ferns, Panangaden and Precup (2004) relaxed this equivalence into a metric. For a fixed policy $\pi$, with expected reward $r^\pi(s)$ and next-state distribution $P^\pi(\cdot\mid s)$, the on-policy bisimulation metric used for control from pixels is the fixed point of

$$
\mathcal{F}(d)(s_i,s_j)=\left|r^\pi(s_i)-r^\pi(s_j)\right|+\gamma W_1\left(P^\pi(\cdot\mid s_i),P^\pi(\cdot\mid s_j);d\right),
$$

where $W_1(\cdot,\cdot;d)$ is the Wasserstein-1 distance computed with $d$ as the ground metric. Because $W_1$ is 1-Lipschitz in its ground metric, $\mathcal{F}$ is a $\gamma$-contraction in the supremum norm, so the fixed point $d^\pi$ exists and is unique. It bounds value differences: if $V$ is 1-Lipschitz with respect to $d^\pi$, then $|(\mathcal{T}^\pi V)(s_i)-(\mathcal{T}^\pi V)(s_j)|\le|r^\pi(s_i)-r^\pi(s_j)|+\gamma|\mathbb{E}_{P_i}V-\mathbb{E}_{P_j}V|\le\mathcal{F}(d^\pi)(s_i,s_j)=d^\pi(s_i,s_j)$, by the dual (Kantorovich–Rubinstein) form of $W_1$, so the Lipschitz property is preserved by the Bellman operator and holds for its fixed point: $|V^\pi(s_i)-V^\pi(s_j)|\le d^\pi(s_i,s_j)$. An encoder $\phi$ trained so that $\Vert\phi(s_i)-\phi(s_j)\Vert_1\approx d^\pi(s_i,s_j)$ maps images that differ only in task-irrelevant detail (a moving background, weather, lighting) to nearby points and makes every value function Lipschitz in the embedding. Deep bisimulation for control (DBC; Zhang et al., 2021) implements this by sampling pairs within a batch and regressing the embedding distance onto $|r_i-r_j|+\gamma W_2(\hat P(\cdot\mid\bar z_i,a_i),\hat P(\cdot\mid\bar z_j,a_j))$, where $\hat P$ is a learned Gaussian latent dynamics model whose Wasserstein-2 distance has the closed form $\Vert\mu_i-\mu_j\Vert^2+\Vert\Sigma_i^{1/2}-\Sigma_j^{1/2}\Vert_F^2$, and the bars mean that targets are computed with stopped gradients; on control tasks with natural-video backgrounds it was markedly more robust than reconstruction-based encoders. Its failure modes follow from the definition. When rewards are sparse, the reward term is zero almost everywhere early in training and the metric collapses toward zero, so every state looks bisimilar and the encoder learns nothing; and errors in the learned dynamics model enter the target directly. Later work on robust bisimulation learning addressed both, but the conclusion for practice is that bisimulation objectives are most useful when rewards are dense enough to separate states.

**Self-prediction without collapse.** Objectives such as SPR train an online encoder $\phi$ and a predictor so that the predicted next latent matches a target latent $\bar\phi(o_{t+1})$ computed by a slowly updated copy with gradients stopped. The constant representation $\phi\equiv0$ minimises such a loss, so why does training not collapse to it? A linear model answers the question exactly. Let the rows of $\Phi\in\mathbb{R}^{n\times k}$ be the representations of $n$ states, $P$ the state-transition matrix under the policy, and $W\in\mathbb{R}^{k\times k}$ a linear latent predictor, with loss $L(\Phi,W)=\tfrac12\Vert\Phi W-P\Phi\Vert_F^2$ (taking the target copy equal to the online one). Suppose the predictor is trained faster than the encoder, so that it sits at its least-squares optimum $W^*=(\Phi^\top\Phi)^{-1}\Phi^\top P\Phi$, whose normal equations say $\Phi^\top(\Phi W^*-P\Phi)=0$. With the target's gradient stopped, the encoder follows $\dot\Phi=-(\Phi W^*-P\Phi)W^{*\top}$, and the Gram matrix of the representation evolves as

$$
\frac{d}{dt}\Phi^\top\Phi=\Phi^\top\dot\Phi+\dot\Phi^\top\Phi=-\Phi^\top(\Phi W^*-P\Phi)W^{*\top}-W^*(\Phi W^*-P\Phi)^\top\Phi=0 .
$$

The Gram matrix is conserved, so the representation cannot shrink to zero or lose rank. If instead the gradient also flows through the target, the dynamics gain the term $P^\top(\Phi W^*-P\Phi)$, and the same calculation gives

$$
\frac{d}{dt}\Phi^\top\Phi=-2(P\Phi)^\top(I-\Pi_\Phi)(P\Phi)\preceq0,\qquad \Pi_\Phi=\Phi(\Phi^\top\Phi)^{-1}\Phi^\top,
$$

a monotone shrinkage that stops only when the span of $\Phi$ happens to be invariant under $P$. This linear analysis follows Tang et al. (2023), who also relate the stable points of the stop-gradient dynamics to eigenvectors of $P$; why that matters is visible in the value function itself: for a symmetric $P$ with eigenpairs $(\lambda_i,u_i)$, $V=(I-\gamma P)^{-1}r=\sum_i(1-\gamma\lambda_i)^{-1}u_iu_i^\top r$, so components along eigenvectors with $\lambda_i$ near 1 are amplified by up to $(1-\gamma)^{-1}$ and dominate every value function. A representation spanning the leading eigenvectors of $P$ is therefore the one in which values are easiest to represent. The laboratory runs both dynamics on a 30-state reversible chain with $k=3$. With the stopped gradient, the Gram matrix changes by $7\times10^{-3}$ in relative terms over 20,000 Euler steps (discretisation error of a conserved quantity), and the learned subspace coincides with the eigenspace of the three largest eigenvalues (1, 0.627, 0.581; smallest principal-angle cosine 1.000). With the full gradient, the Gram matrix shrinks by 73 percent, and the representation settles in an invariant subspace with eigenvalues 0.369, 0.332 and 0.244, orthogonal to the leading eigenspace (cosine 0.000). The alignment with the leading eigenvectors is an observation of this run and of Tang et al.'s analysis, not something proved here; nonlinear encoders, momentum targets and imperfect predictors weaken the guarantee, which is why practical systems add normalisation of the latents and monitor their rank.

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

Sample efficiency is the amount of environment interaction needed to reach a given level of performance. It matters most where interaction is expensive (real robots, real users, slow simulators, expensive model rollouts) and matters less where simulation is cheap and parallel, in which case wall-clock time and compute efficiency matter more. The levers are the following.

**Reuse data more.** Off-policy methods with replay reuse each transition many times. The **replay ratio** (gradient updates per environment step) can be raised, but high ratios cause overfitting to early data and loss of **plasticity**, the network's ability to keep learning: Nikishin et al. (2022) named the tendency to overfit early experience the *primacy bias* and showed that periodically resetting the last layers (or the whole network, while keeping the replay buffer) restores learning; D'Oro et al. (2023) showed that with resets the replay ratio can be raised much further; and Schwarzer et al. (2023, "Bigger, Better, Faster") combined larger networks, high replay ratios, resets and other refinements to report human-level aggregate performance on Atari 100k. Related work documents dormant neurons (Sokar et al., 2023) and other symptoms of plasticity loss (Lyle et al., 2023).

**Give the encoder more signal**: augmentation, auxiliary objectives and pretrained representations, as above.

**Learn a model** of the environment and use it to plan or to generate imagined experience (the next section). Model-based methods are typically far more sample efficient when the dynamics can be learned well.

**Use prior data.** Offline datasets of demonstrations or previous policies' experience can pretrain the policy and value function, followed by online fine-tuning. Naive initialisation from offline reinforcement learning often loses performance at the start of online training. The reason is in how conservative offline methods work: to avoid trusting values of actions absent from the data, a method such as CQL (Chapter 30) pushes down the Q-values of actions outside the data distribution, so its estimates sit below the true values, sometimes below the value of the data-collecting policy itself. When online fine-tuning begins, the first new actions the policy tries return outcomes whose observed values exceed these pessimistic estimates by different amounts, the estimates are corrected unevenly, and the policy is temporarily driven toward worse actions before values recover, wasting interaction and sometimes failing to recover. Cal-QL (Nakamoto et al., 2023) calibrates the conservative estimates by bounding them below by the value of a reference policy (estimated by Monte Carlo returns in the data), which removes the initial collapse. RLPD (Ball et al., 2023) takes another route: no offline pretraining at all, but an off-policy agent with a high replay ratio whose every batch is half offline data and half online data ("symmetric sampling"), with layer normalisation in the critic to stop value extrapolation and an ensemble of critics; this simple recipe matched or beat more complex offline-to-online methods on the benchmarks it was tested on. In practice the choice depends on the data: plentiful high-quality demonstrations favour pretraining followed by careful fine-tuning, and mixed or low-quality data favour RLPD-style mixing.

**Explore better** (a later section): an agent that never visits the rewarding region learns nothing however efficiently it uses data.

**Choose the problem formulation**: a well-shaped reward, a better action space (end-effector deltas rather than joint torques, discrete high-level actions rather than low-level controls), demonstrations, or a curriculum can reduce the required interaction by orders of magnitude, often more than any algorithmic change.

### Plasticity: what is lost, how to measure it, and how it is restored

Reinforcement learning is a sequence of regression problems with moving targets: the bootstrap targets change as the value estimate changes, and the data change as the policy changes. A network trained on such a sequence can lose the ability to fit new targets even though its capacity is unchanged, which is called **loss of plasticity**. Dohare et al. (2024, in *Nature*) showed that standard deep-learning methods trained on long sequences of tasks, on ImageNet-derived problems, CIFAR-100 and reinforcement-learning tasks, gradually lose plasticity until they learn no better than a shallow network, and that a variant of backpropagation that keeps reinitialising a small fraction of low-utility units does not lose it. The replay-ratio results of the previous paragraphs are the same phenomenon seen from the sample-efficiency side: more updates per environment step fit early data more tightly and make the network less able to fit later data.

Several mechanisms have been identified, and each comes with a measurement. **Dormant units**: a ReLU unit whose pre-activation is negative on every input receives zero gradient and stays dead. Sokar et al. (2023) score unit $i$ of a layer by $s_i=\mathbb{E}_x|h_i(x)|\big/\big(\tfrac1N\sum_j\mathbb{E}_x|h_j(x)|\big)$ and call it dormant when $s_i\le\tau$ for a small threshold; the fraction of dormant units rises during training on moving targets. **Feature-rank collapse**: the singular values $\sigma_1\ge\sigma_2\ge\dots$ of the matrix of penultimate features over a batch concentrate on a few directions, which is measured by the effective rank $\exp\big(-\sum_k p_k\log p_k\big)$ with $p_k=\sigma_k/\sum_j\sigma_j$; Kumar et al. (2021) linked a low feature rank in bootstrapped value learning to poor performance ("implicit under-parameterisation"). **Growth of parameter and pre-activation norms**, which sharpens the loss landscape and makes fixed optimiser step sizes inappropriate (Lyle et al., 2023), and **stale optimiser statistics**, since Adam's moment estimates carry information from earlier targets. These causes interact, and no single metric predicts plasticity loss in every setting; that is the current state of the research rather than a settled theory.

The remedies act on these mechanisms. **Resets** (Nikishin et al., 2022) reinitialise the last layers, or the whole network, periodically while keeping the replay buffer, which restores gradient flow at the cost of a temporary drop in performance that the buffer quickly repairs. **Shrink and perturb** (Ash and Adams, 2020) replaces the parameters by $\lambda\theta+(1-\lambda)\theta_0'$, where $\theta_0'$ is a fresh draw from the initialisation distribution: shrinking reduces the norms and the fresh component revives dead units, while most of what was learned survives. **Continual backpropagation** (Dohare et al., 2024) tracks a utility for each hidden unit (its activation magnitude weighted by its outgoing weights) and continually reinitialises a small fraction of the least useful mature units, which is a reset at the granularity of single units. **Architectural normalisation** keeps activations and gradients well scaled: layer normalisation in the critic, already noted above, and the SimBa architecture (Lee et al., ICLR 2025), which combines observation normalisation, residual feedforward blocks and layer normalisation and reports that scaling up the network then improves sample efficiency for off-policy, on-policy and unsupervised algorithms, the opposite of the earlier experience that larger networks made deep reinforcement learning less stable. BBF (Schwarzer et al., 2023) combined larger networks with resets and a high replay ratio.

The laboratory trains a three-layer ReLU network with Adam on 30 successive regression tasks, each a new set of random targets on the same 256 inputs, for 150 steps per task, with three seeds. Without intervention, the normalised training loss at the end of a task rises from $0.009$ (tasks 1–5) to $0.364$ (tasks 26–30), the fraction of dormant units in the second hidden layer rises from 0.14 to 0.91, and the effective rank of its features falls from 70 to 8. Shrink and perturb before each task ($\lambda=0.8$) keeps the late loss at $0.006$, with 48 percent dormant units and an effective rank of 35; a full reset every ten tasks gives $0.039$. The experiment is deliberately the simplest setting in which the effect appears (memorising random targets, which is harder than most reinforcement-learning regressions), and the specific numbers depend on the learning rate, the optimiser and the task sequence; what it shows reliably is the co-occurrence of rising loss, dormant units and rank collapse, and their reversal by injecting fresh parameters.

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

## World models

A world model learns the environment's dynamics in a compact latent space and lets the agent plan or learn from imagined trajectories. The **Dreamer** family (Hafner et al., 2020, 2021, 2023) is the most developed line for pixel observations. Its **recurrent state-space model** has a deterministic recurrent state $h_t$ and a stochastic latent $z_t$; an encoder infers $z_t$ from the observation and $h_t$ (the posterior), a prior predicts $z_t$ from $h_t$ alone, and heads predict the observation (by reconstruction), the reward and episode continuation. Training maximises a variational bound: reconstruction and reward likelihoods plus a KL term between posterior and prior. The actor and critic are then trained entirely on imagined rollouts of the prior from states sampled from replay, using $\lambda$-returns computed from predicted rewards and values, with gradients of the actor flowing either through the learned dynamics (for continuous actions) or by a policy-gradient estimator.

DreamerV3 (Hafner et al., 2023) aimed at one set of hyperparameters across very different domains (continuous control, Atari, procedurally generated games, Minecraft) and introduced robustness devices that are useful well beyond world models. **Symlog** targets, $\mathrm{symlog}(x)=\mathrm{sign}(x)\log(1+|x|)$, compress large magnitudes while remaining approximately the identity near zero, so that reward and observation scales that vary by orders of magnitude across tasks need no manual normalisation. The critic and reward predictor are trained as **classifiers over discretised bins** with a **two-hot** target: a scalar $y$ in symlog space is represented by weights on the two nearest bin centres $b_k\le y<b_{k+1}$, namely $1-w$ and $w$ with $w=(y-b_k)/(b_{k+1}-b_k)$, so that the expected bin value reproduces $y$ exactly; cross-entropy on such targets gives gradients whose scale does not depend on the return's magnitude. Returns used for the actor are normalised by a running estimate of their 5th-to-95th percentile range, floored at 1 so that small returns are not amplified. The KL term is split into two terms with different weights ("KL balancing") so that the prior is trained toward the posterior faster than the posterior is regularised toward the prior, and **free bits** stop the KL from being minimised below a threshold, avoiding collapse of the latent. The laboratory verifies that the symlog and two-hot encoding round-trips returns from $-3\times10^3$ to $10^5$ exactly.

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

Other designs drop reconstruction. **TD-MPC2** (Hansen, Su and Wang, 2024) learns a latent model trained only by latent consistency, reward and value prediction, and plans with model-predictive path integral control in latent space, guided by a learned policy and value; a single agent was trained across dozens of continuous-control tasks. **MuZero** (Chapter 30) learns a model whose only job is to predict rewards, values and policies for tree search, and **EfficientZero** (Ye et al., 2021) added self-supervised consistency and other changes for Atari 100k. Large video-trained generative models are increasingly studied as world models and simulators, but their use for policy learning is still an open research area whose evaluation must check that imagined dynamics are accurate where the policy goes, not only that generated video looks plausible.

World models help when the dynamics are learnable from modest data and when imagined rollouts are accurate over the horizon that matters. They fail by **model exploitation**: the policy finds states where the model is wrong in its favour. The simulation lemma of Chapter 27 quantifies how model error becomes value error; the remedies are short imagined horizons, ensembles that measure model uncertainty, and continued collection of real data in the states the policy visits.

### The world-model objective, derived

The Dreamer training objective is a variational bound, and writing it out explains the devices described above. The recurrent state is deterministic given the past, $h_t=f_\theta(h_{t-1},z_{t-1},a_{t-1})$, so the only latent random variables are the stochastic states $z_{1:T}$. The model defines $p_\theta(o_{1:T},r_{1:T}\mid a_{1:T})=\int\prod_t p_\theta(o_t,r_t\mid h_t,z_t)\thinspace p_\theta(z_t\mid h_t)\thinspace dz_{1:T}$, with the prior $p_\theta(z_t\mid h_t)$ acting as the learned dynamics. Introduce the posterior $q_\theta(z_{1:T})=\prod_tq_\theta(z_t\mid h_t,o_t)$, multiply and divide inside the integral, and apply Jensen's inequality to the logarithm of an expectation:

$$
\log p_\theta(o_{1:T},r_{1:T}\mid a_{1:T})\ \ge\ \sum_{t=1}^T\mathbb{E}_{q}\left[\log p_\theta(o_t\mid h_t,z_t)+\log p_\theta(r_t\mid h_t,z_t)\right]-\sum_{t=1}^T\mathbb{E}_{q}\left[\mathrm{KL}\left(q_\theta(z_t\mid h_t,o_t)\Vert p_\theta(z_t\mid h_t)\right)\right].
$$

The first sum asks the latent state to explain the observation and the reward (DreamerV3 adds a continuation-flag likelihood the same way); the KL term asks the posterior, which sees the observation, to be predictable by the prior, which does not. The KL gradient pulls on both distributions, and the two pulls have different meanings: moving the prior toward the posterior is learning the dynamics, while moving the posterior toward the prior makes the representation easier to predict, and if that pull dominates the posterior can become uninformative. DreamerV3 therefore splits the term into a dynamics loss $\max(1,\mathrm{KL}(\mathrm{sg}(q)\Vert p))$ and a representation loss $\max(1,\mathrm{KL}(q\Vert\mathrm{sg}(p)))$, where $\mathrm{sg}$ stops gradients, weighted 0.5 and 0.1 in the published configuration; the clipping at one nat ("free bits") switches off the KL pressure once the two distributions are close, so that capacity is spent on reconstruction rather than on squeezing the KL further. The stochastic state is a vector of categorical variables (32 variables with 32 classes in the published model), sampled as one-hot vectors with straight-through gradients, $z=\mathrm{onehot}+p-\mathrm{sg}(p)$, which passes the gradient of the probabilities through the discrete sample; mixing one percent of a uniform distribution into each categorical keeps probabilities away from zero so that the KL terms stay finite.

Behaviour is learned in imagination. From posterior states taken from replay, the prior and the actor are rolled out for a short horizon $H$ (15 steps in DreamerV3), the reward and continuation heads label the imagined steps, and the critic is trained toward the $\lambda$-return

$$
R_t^\lambda=r_t+\gamma c_t\left((1-\lambda)v(s_{t+1})+\lambda R_{t+1}^\lambda\right),\qquad R_H^\lambda=v(s_H),
$$

where $c_t$ is the predicted probability that the episode continues. Unrolling the recursion shows that $R^\lambda_t$ is the mixture $\sum_{n\ge1}(1-\lambda)\lambda^{n-1}G_t^{(n)}$ of $n$-step returns, with the remaining weight on the longest one, which the laboratory checks numerically; $\lambda$ trades the bias of bootstrapping from an imperfect critic against the compounding error of trusting the model over long horizons. The actor maximises the normalised return advantage plus an entropy bonus; DreamerV2 used the REINFORCE estimator for discrete actions and gradients through the differentiable learned dynamics for continuous ones, and DreamerV3 normalises returns by the running 5th-to-95th-percentile range floored at one, as described above. DreamerV3 was published in *Nature* in 2025, with results reported on more than 150 tasks with a single configuration and, applied without human data or curricula, the first agent reported to collect diamonds in Minecraft from scratch.

**Model exploitation, quantified.** The simulation lemma (Chapter 27) bounds the value error of a fixed policy evaluated in a model whose transition and reward errors are uniformly small. The bound is uniform, but a learned model's error is not: it is small where the data are and large elsewhere, and a policy optimised against the model is drawn to wherever the model is optimistically wrong. The second part of the laboratory shows the mechanism in its simplest form: a degree-5 polynomial reward model fitted to 60 noisy samples of $r(a)=-a^2$ with actions drawn from $\mathcal{N}(0,0.6^2)$ is maximised over $a\in[-3,3]$. The single model picks $a=+3.00$, where it predicts $+7.44$ and the true reward is $-9.00$; the mean of a 20-member bootstrap ensemble picks the same action (predicting $+9.07$), because averaging does not remove an error that most members share outside the data; maximising the ensemble mean minus one standard deviation picks $a=0.00$, the true optimum. Pessimism with respect to model uncertainty is what removes the exploitation, which is the principle behind penalised model-based offline methods such as MOPO (Yu et al., 2020), whose reward is the model's prediction minus a multiple of an uncertainty estimate, behind the short branched rollouts of MBPO, and behind Dreamer's short imagination horizon.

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

**Beyond recurrent state-space models.** IRIS (Micheli et al., 2023) tokenises frames with a discrete autoencoder and models the token sequence with an autoregressive transformer, learning behaviour in imagination as Dreamer does; DIAMOND (Alonso et al., NeurIPS 2024) models the environment directly in pixel space with a diffusion model, arguing that the discrete latents of earlier world models can discard visual details that matter for control, and reports a mean human-normalised score of 1.46 on Atari 100k for an agent trained entirely in its world model (figures from the paper's abstract); its diffusion model trained on game footage also runs as an interactive neural game engine. Large generative video models trained as interactive world models (Chapter 157) raise the same evaluation question in a harder form: whether the imagined dynamics are accurate where the policy goes, which image-quality metrics do not measure.

## Exploration in high-dimensional observation spaces

Dithering exploration (epsilon-greedy, Gaussian action noise, entropy bonuses) visits states near those already visited and fails when reward requires a long, specific sequence of actions. Directed exploration methods give the agent an **intrinsic reward** for novelty, but novelty in pixel space is not obvious: almost every image is new at the pixel level. The methods differ in how they measure novelty.

**Pseudo-counts** (Bellemare et al., 2016) derive an approximate visit count from a density model of observations and give a bonus proportional to $1/\sqrt{\hat N(s)}$, mirroring the count bonuses that are provably efficient in tabular settings (Chapter 31). **Curiosity by prediction error** rewards transitions that a learned forward model predicts badly; the **intrinsic curiosity module** (Pathak et al., 2017) predicts in a feature space trained by inverse dynamics (predicting the action from consecutive observations), so that features ignore parts of the image the agent cannot influence. Prediction-error methods are vulnerable to the **noisy-TV problem**: a source of irreducible randomness (a television showing random images) remains unpredictable forever and attracts the agent indefinitely. **Random network distillation** (RND; Burda et al., 2019) avoids this by making the prediction target a deterministic function of the observation: a fixed, randomly initialised network maps observations to embeddings, and a predictor network is trained to match them on visited observations; the prediction error is small on observations similar to those seen often and large on novel ones, and it does not stay high for stochastic transitions because the target does not depend on the next state. RND made large progress on Montezuma's Revenge, a game with sparse rewards. Practical details matter: intrinsic rewards are normalised by a running estimate of their standard deviation, observations are normalised before the target network, and intrinsic and extrinsic returns are often given separate value heads and discount factors, with the intrinsic return treated as non-episodic.

The laboratory trains an RND predictor on 64 states visited with geometrically decaying frequency and checks that the bonus decreases with the visit count: the Spearman rank correlation between bonus and count is $-0.972$, the bonus on the most-visited state is essentially zero, and the bonus on never-visited states is the largest.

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

Two other families complete the picture. **Go-Explore** (Ecoffet et al., 2021) keeps an archive of discretised "cells" (for example downscaled images), returns to promising cells by restoring the simulator state or by a goal-conditioned policy, and explores from there, which separates the problem of remembering frontiers from the problem of reaching them; it solved hard-exploration Atari games, at the cost of relying on a hand-designed cell representation or simulator resets. **Posterior-sampling-style exploration** approximates Thompson sampling with an ensemble of value functions (Bootstrapped DQN; Osband et al., 2016), each trained on a bootstrap of the data with different random priors, and acts greedily with respect to one member per episode; this gives temporally consistent, directed exploration. Entropy regularisation (maximum-entropy reinforcement learning, as in SAC) keeps policies stochastic and robust but does not by itself direct exploration toward novel states.

### Counts, pseudo-counts, and why prediction error measures novelty

The count bonus that the deep methods imitate has a short justification. For a reward bounded in $[0,1]$ observed $N$ times, Hoeffding's inequality gives $|\hat r-r|\le\sqrt{\log(2/\delta)/(2N)}$ with probability at least $1-\delta$, so acting greedily with respect to $\hat r+\beta/\sqrt N$ is optimistic in the face of uncertainty; model-based interval estimation with an exploration bonus (MBIE-EB; Strehl and Littman, 2008) adds $\beta/\sqrt{N(s,a)}$ to the reward and has polynomial sample-complexity guarantees in tabular problems. The difficulty with images is that $N(s)$ is zero for almost every state.

**Pseudo-counts** (Bellemare et al., 2016) recover a count from a density model. Let $\rho_n(x)$ be the probability the model assigns to $x$ after training on $n$ observations, and $\rho_n'(x)$ the probability it would assign after one more training step on $x$ itself (the *recoding probability*). For an empirical frequency model these are $N(x)/n$ and $(N(x)+1)/(n+1)$. Asking a general model to behave like a frequency model with some pseudo-count $\hat N(x)$ and pseudo-total $\hat n$ gives two equations, $\rho_n=\hat N/\hat n$ and $\rho'_n=(\hat N+1)/(\hat n+1)$. Substituting $\hat N=\rho_n\hat n$ into the second, $\rho'_n(\hat n+1)=\rho_n\hat n+1$, so

$$
\hat n=\frac{1-\rho_n'(x)}{\rho_n'(x)-\rho_n(x)},\qquad \hat N(x)=\frac{\rho_n(x)\left(1-\rho_n'(x)\right)}{\rho_n'(x)-\rho_n(x)},
$$

which is defined whenever training on $x$ increases its probability ($\rho'_n>\rho_n$, a "learning-positive" model). The bonus is then $\beta/\sqrt{\hat N(x)+0.01}$. The laboratory checks that the formula returns the exact counts for the empirical model and $N+\tfrac12$ for the Krichevsky–Trofimov estimator $(N+\tfrac12)/(n+K/2)$, as the algebra predicts. In deep settings the density model is a pixel-level generative model (Bellemare et al. used a context-tree model; later work used PixelCNN), and the quality of the bonus is the quality of its generalisation: two images that differ only in a moving distractor should share counts, which pixel density models do not ensure.

**Random network distillation as uncertainty.** RND's prediction error has a precise meaning in the linear case. Let the fixed random target be $y(x)=\phi(x)^\top w^*$ with $w^*\sim\mathcal{N}(0,I)$, and let the predictor $\hat w$ be fitted by ridge regression with penalty $\lambda$ to the visited features, stacked as the rows of $\Phi$. Then $\hat w=(\Phi^\top\Phi+\lambda I)^{-1}\Phi^\top\Phi w^*=w^*-\lambda A^{-1}w^*$ with $A=\Phi^\top\Phi+\lambda I$, and the expected squared prediction error at a state with features $\phi$ is

$$
\mathbb{E}_{w^*}\left[\left(\phi^\top(\hat w-w^*)\right)^2\right]=\lambda^2\thinspace\phi^\top A^{-2}\phi .
$$

This is a function of how well the visited data cover the direction $\phi$, closely related to the posterior variance $\lambda\phi^\top A^{-1}\phi$ of Bayesian linear regression with a unit Gaussian prior and noise variance $\lambda$; the connection between fitting a random prior function and approximate posterior sampling is the idea behind the randomised prior functions of Osband et al. (2018). Two consequences follow. With one-hot features the error is $\lambda^2/(N+\lambda)^2$, so the bonus $\sqrt{\text{error}}$ decays like $1/N$, faster than the $1/\sqrt N$ of count bonuses, which is one reason RND bonuses are rescaled by running statistics rather than used raw. With shared features, a state's error reflects the coverage of similar states, not its own count. In the laboratory, eight states with correlated five-dimensional features are visited 1 to 207 times; the Monte Carlo error over 20,000 random targets matches $\lambda^2\phi^\top A^{-2}\phi$, its rank correlation with the posterior variance is $0.929$, and its rank correlation with the visit count is only $-0.643$: the state visited once has a smaller bonus than states visited 14 and 24 times, because its features are well covered by other states. That is the behaviour wanted when features capture what matters, and the source of failure when they do not.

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

Combining intrinsic and extrinsic rewards raises its own design questions. RND uses two value heads, with the intrinsic return treated as non-episodic (a game over does not end the stream of novelty) and given its own discount, and the two advantages are added with weights; the intrinsic reward is non-stationary by construction (it decays as states become familiar), so its scale is normalised by a running estimate of the intrinsic return's standard deviation. Without such normalisation, a bonus that was useful early swamps the extrinsic signal or vanishes before the reward has been found.

In reinforcement learning for language and vision-language models, exploration takes a different form: the policy's sampling distribution, controlled by temperature and by the diversity of the group of samples per prompt, determines which solutions are discovered. A recurrent observation is **entropy collapse**: training on verifiable rewards sharpens the policy until it samples nearly the same answer every time, which raises pass@1 but can lower pass@k for large $k$, and stops discovery. Remedies studied include asymmetric clipping that allows low-probability tokens to grow (one of the DAPO modifications; Yu et al., 2025), entropy bonuses, and filtering prompts by difficulty, which the next sections quantify.

## Distributional value learning

Distributional reinforcement learning models the whole distribution of the return rather than its mean. Chapter 28 introduces C51 and its mean-preserving projection; this section gives the theory that interviews for research roles probe, and connects it to the classification-style critics used by DreamerV3 and by recent value-based agents.

**The distributional Bellman equation.** Let $Z^\pi(s,a)$ be the random return from $(s,a)$ under $\pi$. It satisfies the equality in distribution $Z^\pi(s,a)\overset{D}{=}R(s,a)+\gamma Z^\pi(S',A')$ with $S'\sim P(\cdot\mid s,a)$ and $A'\sim\pi(\cdot\mid S')$, which defines an operator $\mathcal{T}^\pi$ on collections of return distributions. The right metric for it is Wasserstein: for distributions on the real line with quantile functions $F_\mu^{-1}$ and $F_\nu^{-1}$, $W_p(\mu,\nu)=\big(\int_0^1|F_\mu^{-1}(\tau)-F_\nu^{-1}(\tau)|^p\thinspace d\tau\big)^{1/p}$, and the supremum version takes the worst state–action pair, $\bar W_p(Z_1,Z_2)=\sup_{s,a}W_p(Z_1(s,a),Z_2(s,a))$. Bellemare, Dabney and Munos (2017) proved that $\mathcal{T}^\pi$ is a $\gamma$-contraction in $\bar W_p$. The proof is a coupling argument: draw the reward once and the two next returns from an optimal coupling of $Z_1(s',a')$ and $Z_2(s',a')$; then $|(R+\gamma X_1)-(R+\gamma X_2)|=\gamma|X_1-X_2|$, so each transition contracts by $\gamma$, and mixing over next states cannot increase $W_p^p$ beyond the mixture of the individual terms. The same operator is *not* a contraction in total variation or in the Kullback–Leibler divergence: adding the same reward to two distributions and scaling them by $\gamma$ does not reduce their total-variation distance, and the KL divergence is infinite between distributions with disjoint supports, which is the usual situation for learned atoms. The control operator, which uses a greedy action at $S'$, is not a contraction in any of these metrics; the means still converge as in ordinary Q-learning, but the distributions need not.

**Quantile representations.** QR-DQN (Dabney et al., 2018) represents each return distribution by $N$ equally weighted atoms $\theta_1,\dots,\theta_N$. The $W_1$-closest such distribution to a given $Z$ places atom $i$ at the quantile $F_Z^{-1}(\hat\tau_i)$ with $\hat\tau_i=(2i-1)/(2N)$, because on the interval $\tau\in[(i-1)/N,i/N]$ the integral $\int|F_Z^{-1}(\tau)-\theta_i|\thinspace d\tau$ is minimised by the median of $F_Z^{-1}$ on that interval. The quantiles are learned by quantile regression: the pinball loss $\rho_\tau(u)=u(\tau-\mathbb{1}[u<0])$ has expected derivative $\frac{d}{d\theta}\mathbb{E}[\rho_\tau(Z-\theta)]=F_Z(\theta)-\tau$, which vanishes exactly at the $\tau$-quantile, so the stochastic update $\theta_i\leftarrow\theta_i+\alpha(\hat\tau_i-\mathbb{1}[z<\theta_i])$ with sampled targets $z=r+\gamma\theta_j(s')$ is stochastic approximation of the projected Bellman operator, which Dabney et al. show is a $\gamma$-contraction in $\bar W_\infty$. Deep implementations replace the pinball loss by the quantile Huber loss, which is quadratic near zero and gives smoother gradients. IQN (Dabney et al., 2018) samples $\tau\sim U(0,1)$, embeds it with cosine features, and learns the quantile function continuously, which also allows **risk-sensitive** action selection by distorting $\tau$; acting on the mean of the quantiles below $\alpha$ is acting on the conditional value at risk.

The laboratory learns 32 quantiles on a three-state chain whose middle state pays 10 with probability 0.3 and 0 otherwise. After 150,000 sampled updates, the learned quantiles are within $W_1=0.28$–$0.31$ of the true quantiles in the first two states (on a return range of about 11) and $0.006$ in the last, and the 10th and 90th percentiles are recovered to about $0.1$. The run also exposes a property that is easy to miss: unlike the categorical projection of Chapter 28, the quantile projection does *not* preserve the mean. Even the exact midpoint quantiles of the true return in state 1 average $3.996$ against $E[G]=3.903$, because the distribution has a gap between its modes, and the learned atoms, which are the fixed point of the projected operator rather than the projection of the true distribution, average $3.723$. A second part applies the exact distributional operator to two different Dirac-mixture initialisations with discrete rewards and confirms that the supremum $W_1$ distance shrinks by exactly $\gamma=0.9$ per application, which is the contraction bound attained.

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

**Why distributional critics help, and the link to classification losses.** Acting on the mean of a learned distribution gives, in exact tabular settings, the same policy as expected-value learning, so the benefits observed in deep reinforcement learning are attributed to the learning dynamics rather than to the policy objective: the distributional loss supplies a richer training signal to the shared representation, and cross-entropy over bins gives gradients whose scale does not depend on the magnitude of returns. Farebrother et al. (2024, "Stop regressing") found that training value functions with a classification loss over a histogram of returns (with a Gaussian-smoothed "HL-Gauss" target) scaled better than mean-squared regression across several domains, and DreamerV3's two-hot targets on a symlog scale are a categorical distributional critic in the same spirit. The distribution itself matters when the objective is risk sensitive (safety margins in robotics, tail outcomes in operations), when exploration uses the spread of returns, and when a researcher wants to diagnose a critic: a bimodal predicted return explains a mean that matches no actual outcome.

## Policy stability and optimisation

Instability in reinforcement learning has identifiable causes: targets that move with the policy (bootstrapping), data whose distribution changes with the policy, value and advantage scales that drift over orders of magnitude, overly large policy updates, and networks that lose plasticity. Diagnosing it requires measuring the right quantities.

### On-policy methods

PPO's clipped objective (Chapter 29) is a local surrogate that limits incentives for large policy changes, not a hard trust region, and its practical stability depends on implementation details that are easy to get wrong. Engstrom et al. (2020) showed that code-level choices (value-function clipping, reward scaling, orthogonal initialisation, learning-rate annealing, gradient clipping) accounted for much of PPO's reported advantage over TRPO, and Andrychowicz et al. (2021) trained a very large number of agents to measure which choices matter, finding for example that observation normalisation and the initial scale of the action distribution matter while value clipping does not reliably help. The "37 implementation details of PPO" (Huang et al., 2022) catalogue the details of the reference implementation. The ones a researcher should know without looking up are: **advantage normalisation** per minibatch; **generalised advantage estimation** with correct handling of truncation versus termination (bootstrapping from the value at a time-limit truncation, not at a true terminal state); **observation normalisation** with running statistics, and **reward scaling** by a running estimate of the return's standard deviation; **gradient-norm clipping**; a **learning-rate schedule**; several epochs over minibatches of each rollout, with **early stopping** when an estimate of the KL divergence from the rollout policy exceeds a threshold; and an **entropy coefficient** tuned or annealed. Running statistics for normalisation should be computed with a numerically stable streaming algorithm; the laboratory's parallel Welford update reproduces batch statistics exactly when fed 37 chunks of a stream.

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

The diagnostics to log for every on-policy run are the approximate KL divergence between consecutive policies, the **clip fraction** (share of samples whose ratio was clipped), the policy entropy, the value loss and the **explained variance** of the value function ($1-\mathrm{Var}(R-V)/\mathrm{Var}(R)$, which should rise toward 1 and is negative when the critic is worse than a constant), gradient norms, and the distribution of returns, not only its mean. A rising KL with a rising clip fraction indicates updates that are too large (lower the learning rate or epochs); collapsing entropy early indicates premature convergence; a negative explained variance indicates a critic that has not learned, often because of unnormalised returns.

The KL divergence itself must be estimated from samples. With samples $x\sim q$ and ratio $r=p(x)/q(x)$, three estimators of $\mathrm{KL}(q\Vert p)$ are in common use (Schulman, 2020): $k_1=-\log r$, which is unbiased but has high variance and can be negative; $k_2=\tfrac12(\log r)^2$, which is biased but has low variance; and $k_3=(r-1)-\log r$, which is unbiased (because $\mathbb{E}_q[r]=1$) and always non-negative (because $\log r\le r-1$). GRPO's KL penalty uses $k_3$. In the laboratory, for two categorical distributions with true KL $0.02048$, the estimators average $0.02051$, $0.02034$ and $0.02048$, with standard deviations $0.201$, $0.006$ and $0.007$ per sample: $k_3$ combines the unbiasedness of $k_1$ with the low variance of $k_2$.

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

**Which divergence a KL penalty actually minimises.** An estimator with the right expectation does not guarantee the right gradient, and the difference matters for how a KL term is put into the objective. There are two common placements. In the first, the KL enters the *reward*: each sampled token is charged $\beta\log(\pi_\theta/\pi_{\mathrm{ref}})$, and the policy-gradient estimator, which multiplies the return by $\nabla\log\pi_\theta$, then follows the gradient of the reverse divergence $\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})$ correctly. In the second, used by GRPO, an estimator $k(x)$ evaluated on the sampled $x\sim\pi_\theta$ is added to the *loss* and differentiated directly, with the sample held fixed. Write $r=\pi_{\mathrm{ref}}(x)/\pi_\theta(x)$ and note $\nabla_\theta r=-r\nabla_\theta\log\pi_\theta(x)$. Then

$$
\nabla k_1=\nabla\log\pi_\theta,\qquad \nabla k_2=\log\frac{\pi_\theta}{\pi_{\mathrm{ref}}}\nabla\log\pi_\theta,\qquad \nabla k_3=(1-r)\nabla\log\pi_\theta ,
$$

and taking expectations under $x\sim\pi_\theta$, using $\mathbb{E}_{\pi_\theta}[\nabla\log\pi_\theta]=0$,

$$
\mathbb{E}[\nabla k_1]=0,\qquad \mathbb{E}[\nabla k_2]=\nabla_\theta\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}}),\qquad \mathbb{E}[\nabla k_3]=-\sum_x\pi_{\mathrm{ref}}(x)\nabla\log\pi_\theta(x)=\nabla_\theta\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta).
$$

Used as a loss, $k_1$ regularises nothing in expectation, $k_2$ gives exactly the gradient of the reverse KL, and $k_3$, the unbiased estimator of the reverse KL's *value*, gives the gradient of the *forward* KL. The forward and reverse divergences coincide to second order near $\pi_{\mathrm{ref}}$, so the distinction is small while the policy stays close to the reference and grows as it drifts; the forward KL is mass-covering (it penalises putting low probability where the reference has mass), the reverse mode-seeking. Several 2025 analyses of KL-regularised policy gradients for language models made this point; the derivation above is self-contained, and the laboratory confirms all three identities exactly on a five-way softmax policy, with a finite-difference check of the reverse-KL gradient.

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

**Entropy dynamics.** Why does entropy collapse under reward maximisation, and what controls its speed? For a softmax policy $\pi=\mathrm{softmax}(\theta)$ with entropy $\mathcal{H}=-\sum_a\pi_a\log\pi_a$, one has $\partial\mathcal{H}/\partial\theta_b=-\pi_b(\log\pi_b+\mathcal{H})$, so an update $\Delta\theta_a=\eta g_a$ changes the entropy, to first order, by

$$
\Delta\mathcal{H}\approx-\eta\sum_b\pi_b\left(\log\pi_b-\mathbb{E}_\pi[\log\pi]\right)g_b=-\eta\thinspace\mathrm{Cov}_{a\sim\pi}\left(\log\pi_a,g_a\right).
$$

For a natural-gradient (or tabular soft policy-iteration) step, $g_a$ is the advantage $A(a)$; for the vanilla gradient of the expected reward, $g_a=\pi_a(A(a)-\mathbb{E}_\pi A)$. Entropy falls whenever actions that are already likely also have positive advantage, which is the normal situation when a pretrained model is fine-tuned on rewards it already partly earns: the model is confident and right on the easy cases, and every update sharpens it further. Cui et al. (2025) made this covariance argument for language-model RL and proposed restricting updates on the high-covariance tokens; asymmetric clipping (DAPO's higher upper clip bound) and entropy bonuses are other responses. The laboratory confirms the first-order formula to within $10^{-8}$ for both gradient forms; the next section shows what the collapse does to pass@k.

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

### Off-policy methods and value learning

Value-based and actor-critic methods are stabilised by **target networks** (slowly updated copies used for bootstrap targets), **clipped double Q-learning** (the minimum of two critics, as in TD3 and SAC, against overestimation), **n-step returns** (faster reward propagation at the cost of off-policy bias), **normalisation layers in critics** (layer normalisation has been found to prevent divergence at high replay ratios and with offline data), and **scale-invariant value targets** (PopArt normalisation, which rescales outputs while preserving predictions, or the symlog and two-hot devices above). Overestimation, divergence and plasticity loss show up as Q-values that grow without bound relative to achievable returns, as a critic loss that stops decreasing, and as a rising fraction of inactive units.

### Distributed actors and policy lag

At scale, many actors generate experience with a slightly old copy of the policy while a central learner updates it, which makes even nominally on-policy algorithms off-policy. **IMPALA** (Espeholt et al., 2018) corrects for the lag with **V-trace** targets,

$$
v_s=V(x_s)+\sum_{t=s}^{s+n-1}\gamma^{t-s}\left(\prod_{i=s}^{t-1}c_i\right)\rho_t\left(r_t+\gamma V(x_{t+1})-V(x_t)\right),
$$

with truncated importance weights $\rho_t=\min(\bar\rho,\pi(a_t\mid x_t)/\mu(a_t\mid x_t))$ and $c_i=\min(\bar c,\pi(a_i\mid x_i)/\mu(a_i\mid x_i))$, where $\mu$ is the behaviour policy. When $\pi=\mu$ (and $\bar\rho,\bar c\ge1$), every weight is 1 and $v_s$ is the n-step return, which the laboratory checks; truncation at $\bar\rho$ biases the fixed point toward a policy between $\mu$ and $\pi$ in exchange for bounded variance. The same concern arises in reinforcement learning for large models, where rollout generation and training run on different hardware and possibly different numerical stacks, so the sampling policy's log-probabilities differ slightly from the trainer's; importance corrections or keeping the two in lockstep are the remedies.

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

### What V-trace and Retrace converge to

The statement that truncation "biases the fixed point toward a policy between $\mu$ and $\pi$" can be made exact. Take expectations of the V-trace update under the behaviour policy. Let $d(x)$ be the expected first correction at state $x$, $\mathbb{E}_\mu[\rho_t\delta_t\mid x_t=x]$, and let $M(x,x')=\sum_a\mu(a\mid x)c(x,a)P(x'\mid x,a)$ be the transition matrix weighted by the trace coefficients. The expected correction summed over the trajectory is $\sum_t\gamma^tM^td=(I-\gamma M)^{-1}d$, and $I-\gamma M$ is invertible because $c\le\pi/\mu$ makes the rows of $M$ sum to at most one. A fixed point $V$ therefore makes the expected first correction vanish at every state:

$$
\sum_a\mu(a\mid x)\min\left(\bar\rho,\frac{\pi(a\mid x)}{\mu(a\mid x)}\right)\left(r(x,a)+\gamma\mathbb{E}\left[V(x')\mid x,a\right]-V(x)\right)=0\quad\text{for all }x .
$$

The weights $\mu\min(\bar\rho,\pi/\mu)=\min(\bar\rho\mu,\pi)$ are non-negative; dividing by their sum defines the policy

$$
\pi_{\bar\rho}(a\mid x)=\frac{\min\left(\bar\rho\mu(a\mid x),\pi(a\mid x)\right)}{\sum_b\min\left(\bar\rho\mu(b\mid x),\pi(b\mid x)\right)},
$$

and the condition becomes $V(x)=\sum_a\pi_{\bar\rho}(a\mid x)(r(x,a)+\gamma\mathbb{E}[V(x')\mid x,a])$, the Bellman equation of $\pi_{\bar\rho}$. Hence the fixed point is $V^{\pi_{\bar\rho}}$ (Espeholt et al., 2018). Three consequences are worth knowing. With $\bar\rho=\infty$ the target policy is recovered; with $\bar\rho\to0$ the policy tends to $\mu$; and $\bar c$ does not appear in the fixed point at all, only in the contraction rate, so truncating the traces trades speed for variance without adding bias. The policy gradient in IMPALA uses $\rho_s$ and the V-trace target $v_{s+1}$, so with $\bar\rho<\infty$ it improves $\pi$ against the values of $\pi_{\bar\rho}$, a bias that is small when the lag is small.

**Retrace** (Munos et al., 2016) corrects action values instead. Its operator is $\mathcal{R}Q(x,a)=Q(x,a)+\mathbb{E}_\mu\big[\sum_{t\ge0}\gamma^t\big(\prod_{i=1}^tc_i\big)\delta_t\big]$ with $\delta_t=r_t+\gamma\mathbb{E}_{\pi}Q(x_{t+1},\cdot)-Q(x_t,a_t)$ and $c_i=\lambda\min(1,\pi(a_i\mid x_i)/\mu(a_i\mid x_i))$. Because the target already uses the expectation under $\pi$ and only the traces are truncated, the first correction has zero mean at $Q^\pi$ whatever $\mu$ is, and Munos et al. prove that $\mathcal{R}$ is a $\gamma$-contraction around $Q^\pi$ for any behaviour policy ("safe"), with traces that are as long as possible when $\mu$ is close to $\pi$ ("efficient"). The laboratory evaluates both operators exactly, by propagating state distributions rather than sampling, on a five-state, three-action MDP with a sharply peaked target policy and a flatter behaviour policy. V-trace converges to $V^\pi$ with $\bar\rho=\infty$, and to $V^{\pi_{\bar\rho}}$ to within $4\times10^{-11}$ for $(\bar\rho,\bar c)=(1,1)$, $(1,0.5)$ and $(0.5,0.5)$, while differing from $V^\pi$ by up to 1.07 and 2.22. The two settings with $\bar\rho=1$ share their fixed point but need 504 and 573 iterations to reach a tolerance of $10^{-12}$: $\bar c$ changes the speed, not the destination. Retrace with $\lambda=1$ and $\lambda=0.5$ converges to $Q^\pi$ in both cases.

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

### Importance ratios for sequence policies and the rollout–training mismatch

In reinforcement learning for language and vision-language models, an "action" is a response of $L$ tokens and the reward is assigned to the whole response. The importance ratio of a response sampled from $\mu$ and evaluated under $\pi_\theta$ is the product of $L$ token ratios, $w=\prod_{t=1}^Lr_t$ with $r_t=\pi_\theta(y_t\mid y_{<t})/\mu(y_t\mid y_{<t})$. If the per-token log-ratios are independent with variance $\sigma^2$ and $\mathbb{E}[r_t]=1$, then $\log w$ has variance $L\sigma^2$ and, under a log-normal approximation, $\mathrm{sd}(w)=\sqrt{e^{L\sigma^2}-1}$: the sequence ratio's variance grows exponentially in length. Token-level methods sidestep this by applying the ratio and the clip per token, $\sum_t\min(r_t\hat A,\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A)$, with the same sequence advantage $\hat A$ for every token. That objective is not an importance-sampling correction of any sequence-level objective (the correct weight of a token's score term would include the ratios of all earlier tokens); it is a surrogate that is accurate only when $\pi_\theta$ and $\mu$ are close, which is why PPO-style training of language models depends on small updates.

**GSPO** (Zheng et al., 2025, from the Qwen team) argues that, since the reward is given to the sequence, the off-policy correction and the clipping should be too. It uses the length-normalised sequence ratio $s=w^{1/L}=\exp\big(\tfrac1L\sum_t\log r_t\big)$, the geometric mean of the token ratios, and clips $s$ per response. The normalisation keeps $s$ in a range where a single clip interval works for responses of any length: its log has variance $\sigma^2/L$ rather than $L\sigma^2$. The paper reports more stable training than GRPO, notably for mixture-of-experts models, where token-level ratios fluctuate when the routed experts change between the sampling and the training pass; it also reports that GSPO clips a much larger fraction of tokens than GRPO while training more efficiently. These are the authors' reported results, read here from the paper's abstract and blog; independent replications at scale are limited.

**The rollout–training mismatch.** Large-model RL systems generate rollouts with an inference engine (vLLM, SGLang) and compute gradients with a training framework (FSDP, Megatron), using different kernels, parallelism and sometimes precision. The sampling distribution $\mu$ is then not exactly the policy $\pi_\theta$ whose gradient is computed, even with identical weights, so nominally on-policy training is slightly off-policy. Yao et al. (2025) documented this gap and proposed **truncated importance sampling** (TIS), multiplying each token's gradient by $\min(\pi_\theta/\mu,C)$ with the sampler's probabilities logged at generation time; frameworks such as verl now offer this "rollout correction". The theory is the bias–variance trade-off of the previous subsection: no correction is biased by the mismatch, full importance weighting is unbiased with larger variance, and truncation sits between.

The laboratory quantifies both effects. With per-token log-ratio standard deviation $0.05$, the sequence ratio's standard deviation is $0.20$ at $L=16$ and $0.95$ at $L=256$ (predicted $0.202$ and $0.947$), and 80 percent of 256-token responses fall outside the clip range $[0.8,1.25]$; at $L=2048$ the prediction is 12.9 but 20,000 samples estimate 9.0 with a mean of 0.995 instead of 1, because the log-normal's mass sits in rare enormous ratios that a finite sample under-represents, which is exactly why sequence-level importance weights are unusable at this length. The geometric-mean ratio has standard deviation $0.012$, $0.003$ and $0.001$. A six-action softmax policy with logit mismatch of standard deviation 0.6 (deliberately large, to make the effect visible) shows the gradient-level consequence: without correction, the estimated gradient has cosine $-0.11$ with the true one; full importance weighting is unbiased (bias norm 0.002 against a gradient norm of 0.041) with per-sample norm 0.54 against 0.41; truncation at $C=1.2$ halves the bias of the uncorrected estimate, with cosine 0.54 and per-sample norm 0.46.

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

Reinforcement learning is now applied to large pretrained models that see images and video, in four main forms.

### Vision-language models with verifiable rewards

The recipe of Chapter 36 (sample several responses per prompt, score them with a verifier, update the policy with a group-relative or PPO-style objective and a KL penalty toward a reference) transfers to vision-language models when answers can be checked: visual question answering with exact answers, counting, chart and document understanding with numeric answers, visual mathematics, grounding with a bounding box scored by intersection over union, or spatial reasoning with known ground truth. **GRPO** (Shao et al., 2024) computes each response's advantage as its reward minus the group mean, divided by the group standard deviation, which removes the need for a learned critic. Two properties of this estimator shape the design of training data. First, a group whose responses all receive the same reward has zero advantage for every member and contributes no policy gradient (only the KL term acts). For binary rewards with pass rate $p$ and group size $G$, the probability that a group is informative is $1-p^G-(1-p)^G$: with $G=8$, it is $0.149$ at $p=0.02$ or $0.98$, $0.570$ at $p=0.1$ or $0.9$, and $0.992$ at $p=0.5$. Prompts the model always or never solves waste rollout compute, which is why dynamic sampling (filtering out all-correct and all-wrong groups; one of the DAPO modifications) and difficulty curricula are used. Second, normalising by the group standard deviation gives large weight to groups with small variance, and averaging the loss over each response's length biases the update in favour of short correct and long incorrect responses; Liu et al. (2025) analysed these biases and proposed removing both normalisations.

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

Multimodal settings add failure modes. **Perception errors** (misreading a chart, miscounting objects) and **reasoning errors** are entangled in the outcome reward, so a model can learn to produce plausible reasoning on top of a wrong perception; analysing failures by type and adding perception-specific rewards (grounding, OCR checks) helps. **Reward hacking** exploits the verifier: answer extraction that accepts several formats can be gamed, and rewards based on intersection over union can be inflated by predicting large boxes if the metric is mis-specified. **Language priors** let a model answer correctly without looking at the image on biased datasets, so evaluation needs image-dependent controls (the same question with a different image, or with the image removed).

**The objective in full.** For a prompt $q$ (an image and a question), GRPO samples $G$ responses $o_1,\dots,o_G$ from the rollout policy $\pi_{\mathrm{old}}$, scores them, and maximises

$$
\mathcal{J}(\theta)=\mathbb{E}\left[\frac1G\sum_{i=1}^G\frac1{|o_i|}\sum_{t=1}^{|o_i|}\min\left(r_{i,t}\hat A_i,\ \mathrm{clip}(r_{i,t},1-\epsilon,1+\epsilon)\hat A_i\right)-\beta\thinspace k_3\left(\pi_\theta,\pi_{\mathrm{ref}}\right)_{i,t}\right],\qquad \hat A_i=\frac{R_i-\mathrm{mean}(R)}{\mathrm{std}(R)},
$$

with $r_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\mathrm{old}}(o_{i,t}\mid q,o_{i,<t})$ and the KL estimator added to the loss per token. Every element of this formula has been revised in 2025 work, and each revision corresponds to an analysis given in this chapter or in Chapter 36. The $1/|o_i|$ normalisation and the division by the group standard deviation bias the update (Dr. GRPO; Chapter 36 derives both biases). DAPO raises the upper clip bound so that low-probability tokens can grow, filters groups whose rewards are all equal (the informative-group calculation above), averages the loss over all tokens in the batch rather than per response, and penalises overlong responses. The $k_3$-as-loss term regularises the forward rather than the reverse KL, as derived in the section on policy stability, and several recipes for verifiable rewards drop the KL term entirely. GSPO replaces the token ratios by a length-normalised sequence ratio. A candidate should be able to say, for any of these choices, which bias or variance it addresses.

**Rewards for perception.** Visual-RFT (Liu et al., 2025) applies this recipe to detection and fine-grained classification with rule-based rewards. For detection, predicted boxes are sorted by confidence and matched to ground truth; matches below an IoU threshold count as invalid and unmatched predictions receive IoU 0; the reward adds the average IoU of the predicted boxes, a confidence term that rewards high confidence on matched boxes and low confidence on unmatched ones, and a format term. Averaging IoU over the *predicted* boxes is what makes this reward resistant to the large-box hack described above: an extra or oversized box lowers the average. The paper reports large gains in few-shot detection and one-shot fine-grained classification over supervised fine-tuning; these are the authors' results from the abstract, and an outside reader should note the small number of training examples and the absence, in the version read here, of ablations over the reward's components.

**Sharpening versus new capability.** Yue et al. (NeurIPS 2025) compared models trained with verifiable rewards with their base models across several model families, algorithms and benchmarks, including visual reasoning, and found that the trained models win at small $k$ in pass@k while the base models match or beat them at large $k$; their coverage analysis indicates that the trained models' successful reasoning paths are already in the base model's sampling distribution, and that the set of solvable problems often narrows as training proceeds, whereas distillation from a stronger model did add new reasoning patterns. The entropy formula above gives the mechanism, and a small model shows it. One policy over ten "strategies" is shared by 200 prompts: 180 prompts are solved by strategy 0 (and half of them also by strategy 1), and 20 are solved only by strategy 7, which the base policy samples with probability 0.085. Training with group-relative advantages (groups of 8, 400 updates) raises pass@1 from $0.255$ to $0.898$ and lowers the entropy from $2.229$ to $0.021$; pass@16 falls from $0.968$ to $0.900$ and pass@256 from $1.000$ to $0.907$, because the probability of strategy 7 falls to $0.0003$ and the hard prompts become practically unsolvable. Shared parameters are what make this happen: improving the common case moves probability away from the rare strategies that only the hard prompts need, and those prompts rarely produce a success that could defend them. The remedies follow from the mechanism: keep entropy up where it matters (asymmetric clipping, covariance-based token selection, entropy bonuses), up-weight hard prompts whose groups are informative, and evaluate pass@k at large $k$, not only pass@1, before claiming that a method improved reasoning ability.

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

### Preference-based reinforcement learning for multimodal models

Where answers cannot be verified, rewards come from preference models. A prominent problem in vision-language models is **hallucination**: descriptions of objects or attributes not in the image. RLHF with reward models augmented by factual information (LLaVA-RLHF; Sun et al., 2023) and fine-grained human corrections of hallucinated segments (RLHF-V; Yu et al., 2024) reduced hallucination rates, and direct preference optimisation (Chapter 36) is often used instead of a full reinforcement-learning loop. The usual concerns of reward models apply with more force: preference labels for images are expensive and noisy, and a reward model can prefer longer, more detailed descriptions that contain more hallucinations unless the preference data penalise them.

### Diffusion and flow models

Image generators can be fine-tuned toward rewards such as aesthetic scores, prompt–image alignment judged by a vision-language model, or compressibility. **DDPO** (Black et al., 2024) treats the denoising chain as a multistep decision process. With a prompt $c$, the sampler starts from noise $x_T$ and draws $x_{t-1}\sim p_\theta(x_{t-1}\mid x_t,c)$, a Gaussian whose mean the network predicts and whose variance the schedule fixes, until it reaches the image $x_0$, which receives the reward $r(x_0,c)$. The state is $(c,t,x_t)$, the action is $x_{t-1}$, the policy is $p_\theta$, and the reward is zero except at the last step. The objective $J(\theta)=\mathbb{E}[r(x_0,c)]$ then has the score-function gradient

$$
\nabla_\theta J=\mathbb{E}\left[r(x_0,c)\sum_{t=1}^{T}\nabla_\theta\log p_\theta(x_{t-1}\mid x_t,c)\right],
$$

which is REINFORCE over the denoising trajectory and is exact because each step's log-density is available in closed form. Two conditions follow from the derivation: the sampler must be stochastic (a DDPM sampler, or DDIM with nonzero noise), since a deterministic sampler has no density over actions; and the trajectory's log-probabilities under the sampling parameters must be stored. DDPO reduces variance by normalising rewards per prompt into advantages and allows several gradient steps per batch of samples by replacing $\log p_\theta$ with the importance ratio $p_\theta/p_{\theta_{\mathrm{old}}}$ at each step, clipped as in PPO. Its reward for prompt alignment was itself computed by a vision-language model that described the image and compared the description with the prompt, an example of one multimodal model supplying the reward for another. **DPOK** (Fan et al., 2023) adds a KL regulariser toward the pretrained model, which bounds how far the generator can drift in pursuit of the reward. Where the reward is differentiable, gradients can instead be backpropagated through the sampling chain (DRaFT, AlignProp, and reward feedback learning as in ImageReward), which is more sample efficient but more prone to over-optimisation. **Diffusion-DPO** (Wallace et al., 2024) adapts direct preference optimisation to diffusion models using a bound on the likelihood. The characteristic failure is **reward over-optimisation**: generated images converge to a narrow style that scores highly under the reward model but loses diversity and prompt fidelity, so training is monitored with held-out rewards, diversity measures and human evaluation, and stopped or regularised accordingly.

**Flow models: turning a deterministic sampler into a policy.** Most current image and video generators are flow-matching (rectified-flow) models sampled by an ordinary differential equation, which has no density over actions and so cannot be trained by DDPO's score-function gradient. Flow-GRPO (Liu et al., NeurIPS 2025) and DanceGRPO (Xue et al., 2025) resolve this by sampling instead from a stochastic differential equation with the same marginal distributions. The construction rests on two facts. First, for the interpolation $x_t=(1-t)x_0+t\varepsilon$ between data $x_0$ (at $t=0$) and Gaussian noise $\varepsilon$ (at $t=1$), the learned velocity is $v(x,t)=\mathbb{E}[\varepsilon-x_0\mid x_t=x]$, and the score is determined by it. Tweedie's formula gives $\nabla\log p_t(x)=-\mathbb{E}[\varepsilon\mid x_t=x]/t$, and solving $x=(1-t)\mathbb{E}[x_0\mid x]+t\mathbb{E}[\varepsilon\mid x]$ together with the definition of $v$ for $\mathbb{E}[\varepsilon\mid x]$ gives $\mathbb{E}[\varepsilon\mid x]=x+(1-t)v$, so

$$
\nabla\log p_t(x)=-\frac{x+(1-t)v(x,t)}{t}.
$$

Second, the probability-flow ODE $dx=v\thinspace dt$ and the SDE $dx=\big(v+\tfrac12\sigma_t^2\nabla\log p_t\big)dt+\sigma_tdW$ have the same Fokker–Planck equation, because the added drift $\tfrac12\sigma_t^2\nabla\log p_t$ contributes $-\tfrac12\sigma_t^2\nabla\cdot(p_t\nabla\log p_t)=-\tfrac12\sigma_t^2\Delta p_t$, which cancels the diffusion term $+\tfrac12\sigma_t^2\Delta p_t$. Running this SDE backward in time from noise to data (the reverse-time drift subtracts $\sigma_t^2\nabla\log p_t$) gives the sampler

$$
x_{t-\Delta t}=x_t-\Delta t\left[v(x_t,t)+\frac{\sigma_t^2}{2t}\left(x_t+(1-t)v(x_t,t)\right)\right]+\sigma_t\sqrt{\Delta t}\thinspace\xi,\qquad \xi\sim\mathcal{N}(0,I),
$$

each of whose steps is a Gaussian policy with known mean and variance, so log-probabilities and importance ratios are available for GRPO, for any choice of the noise schedule $\sigma_t$, which controls exploration. Flow-GRPO also trains with far fewer denoising steps than it uses at inference ("denoising reduction"), which the authors report speeds up data collection several-fold without hurting the final model; on the compositional benchmark GenEval they report raising Stable Diffusion 3.5 Medium from 63 to 95 percent accuracy, with little reward hacking by their measurements. DanceGRPO applies the same SDE reformulation across diffusion and rectified-flow models, text-to-image, text-to-video and image-to-video tasks, and several reward models. Both reports are the authors' own results.

The laboratory checks the marginal-preservation argument where everything is exact: data from the two-component mixture $\tfrac12\mathcal{N}(-2,0.3^2)+\tfrac12\mathcal{N}(2,0.3^2)$, for which the velocity and score have closed forms. It first verifies the score identity, then samples 40,000 points with the ODE and with the SDE ($\sigma_t=0.7\sqrt t$, 300 Euler steps). Both match the true marginal at $t=0.5$ (Wasserstein-1 distances $0.010$ and $0.006$, on a distribution of width about 4) and at $t=0$ ($0.031$ for both, which is the level of the Monte Carlo and discretisation error); both put half the mass on each mode, with mode standard deviation $0.30$; and only the SDE yields finite trajectory log-densities.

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

### Vision-language-action models and embodied agents

**Vision-language-action models** output robot actions from images and instructions. RT-2 (Brohan et al., 2023) represented discretised actions as text tokens and fine-tuned a vision-language model on robot data together with web data; OpenVLA (Kim et al., 2024) released an open 7-billion-parameter model trained on a large multi-robot dataset; π0 (Black et al., 2024) added a flow-matching action expert for continuous, high-frequency control. These models are trained mainly by imitation; reinforcement-learning fine-tuning, in simulation or on real robots with learned or engineered rewards, is an active research area whose difficulties are the cost of real interaction, the latency of large models in a control loop, safety during exploration, and evaluation with enough trials to distinguish policies.

**Reinforcement learning for VLA models in 2025–2026.** Three lines of work changed this picture in 2025, and they differ mainly in how they obtain a usable policy gradient from a large action model.

The first treats a VLA with discretised action tokens like a language model and runs outcome-reward RL in simulation. SimpleVLA-RL (Li et al., ICLR 2026) builds on the veRL framework with VLA-specific trajectory sampling, parallel multi-environment rendering and loss computation, trains OpenVLA-OFT with binary task-success rewards, and reports state-of-the-art success on LIBERO and large relative gains on RoboTwin, together with a behaviour the authors call "pushcut", in which the policy discovers action patterns absent from its demonstrations; it also reports real-robot gains over supervised fine-tuning. The figures are the authors' own, from the abstract. Because actions are tokens, the log-probability of an action chunk is a sum of token log-probabilities, and everything in this chapter about group advantages, clipping, entropy and informative groups transfers directly.

The second asks which algorithm and what kind of generalisation. The RL4VLA study (Liu et al., NeurIPS 2025) compared PPO, GRPO and DPO for fine-tuning OpenVLA on pick-and-place tasks and reported that RL, particularly PPO, improves semantic understanding and execution robustness under distribution shift relative to supervised fine-tuning, while visual robustness stays comparable, and that PPO outperformed the language-model-derived GRPO and DPO in this setting; its recipe shares the actor–critic backbone, warms up the model before RL, and uses few PPO epochs. A plausible explanation, not tested in the paper as read here, is that robot episodes with many decisions and partial progress benefit more from a learned critic's per-step credit assignment than from a single group-relative advantage per trajectory.

The third keeps the policy expressive and changes the improvement operator. Flow-matching action experts such as π0 do not give tractable action log-likelihoods under their deterministic samplers, so likelihood-ratio methods do not apply directly (the SDE construction of the previous subsection is one way around this). Physical Intelligence's π\*0.6 paper (arXiv 2511.14759, November 2025) instead trains a value function and conditions the policy on an indicator of whether an action had positive advantage, a method it calls RECAP; data mix demonstrations, autonomous rollouts and teleoperated interventions, a generalist model is pretrained with this offline procedure and then specialised by on-robot collection, and the paper reports more than doubled throughput and roughly halved failure rates on some of its hardest tasks (laundry folding, box assembly, espresso preparation). The details beyond this summary come from the abstract only.

Why advantage conditioning improves a policy can be derived. Let $\mu$ be the policy that generated the data, $A^\mu$ its advantage function, and $I=\mathbb{1}[A^\mu(s,a)>0]$. A model trained on the data with $I$ as an extra input learns $\mu(a\mid s,I)$, and Bayes' rule gives

$$
\mu(a\mid s,I=1)=\frac{\mu(a\mid s)\Pr(I=1\mid s,a)}{\Pr(I=1\mid s)},
$$

which, with the deterministic indicator, is $\mu$ restricted to the actions with positive advantage and renormalised. Under this policy $\mathbb{E}_{a\sim\pi}[A^\mu(s,a)]\ge0$ at every state, with equality only where no action improves on $\mu$, and the performance-difference lemma (Chapter 27), $J(\pi)-J(\mu)=(1-\gamma)^{-1}\mathbb{E}_{s\sim d^\pi}\mathbb{E}_{a\sim\pi}[A^\mu(s,a)]$, then guarantees $J(\pi)\ge J(\mu)$. The improvement is a single policy-improvement step that never leaves the support of the data, which is what makes it safe offline; a softer version weights actions by $\exp(A^\mu/\beta)$, as in advantage-weighted regression, and conditioning with a guidance weight interpolates between the two. The laboratory computes these policies exactly in a six-state MDP: the data policy has $J=0.284$; conditioning on positive advantage gives $5.054$, the exponential weighting with $\beta=0.5$ gives $5.305$, the greedy policy with respect to $Q^\mu$ gives $7.688$, and the optimum is $7.827$. Greedy improvement is larger when $Q^\mu$ is known exactly, but offline it requires trusting value estimates for actions the data rarely contain, which is the failure that conservative offline methods exist to prevent; repeated conditioning steps with fresh data close the gap, as on-robot collection does in RECAP-style training.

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

**Multimodal agents in online environments** operate software through screenshots and accessibility trees (web browsers, desktop operating systems, mobile phones), with benchmarks such as WebArena (Zhou et al., 2024) and OSWorld (Xie et al., 2024). Online reinforcement learning for such agents requires environments that can be reset and parallelised by the thousand, sandboxed so that agents cannot cause harm, with programmatic success checks; long horizons with sparse rewards; and asynchronous rollout systems because episodes vary greatly in length. The worked design below develops such a system.

## Improving domain-specific decisions with measurable gains

Reinforcement learning is one tool for improving decisions, and a research scientist's first contribution is often to decide whether it is the right one. If actions do not affect future states, the problem is a **contextual bandit** (Chapter 31), with simpler and better-understood methods. If good actions can be labelled by experts, **imitation** or supervised learning may suffice, with reinforcement learning reserved for exceeding the experts. If there is a reliable simulator, **simulation-based reinforcement learning** is attractive, subject to the reality gap. If only logged data exist and online exploration is unsafe or costly, **offline reinforcement learning** and **off-policy evaluation** (Chapter 30) are the starting point, with their requirement that the logged policy covers the actions the new policy will take.

**Reward design** encodes the domain's objective, and it is where most projects succeed or fail. A reward that is a proxy for the true objective will be optimised past the point where the proxy and the objective agree (Goodhart's law; Chapter 30), so proxies are chosen with the true objective measured independently, and agents are inspected for unexpected strategies. **Constraints** (safety limits, budgets, fairness requirements) are better expressed as constraints than as penalty terms with hand-tuned weights: a **constrained MDP** (Altman, 1999) maximises reward subject to bounds on expected costs, and Lagrangian methods adjust the penalty weights automatically to meet the bounds.

**Constraints by Lagrangian relaxation.** A constrained MDP maximises $J_r(\pi)$ subject to $J_c(\pi)\le d$, where $J_c$ is the expected discounted cost. Its Lagrangian is $\mathcal{L}(\pi,\lambda)=J_r(\pi)-\lambda(J_c(\pi)-d)$ with $\lambda\ge0$, and the constrained problem is $\max_\pi\min_{\lambda\ge0}\mathcal{L}$. Written in terms of discounted state–action occupancy measures, both $J_r$ and $J_c$ are linear and the feasible set is a polytope, so the problem is a linear program; strong duality holds, $\max_\pi\min_\lambda\mathcal{L}=\min_\lambda\max_\pi\mathcal{L}$, and the optimal policy may need to be stochastic, randomising between actions so that the constraint binds exactly (Altman, 1999). Primal–dual methods alternate a policy-improvement step on $\mathcal{L}(\cdot,\lambda)$ with a projected ascent step on the multiplier, $\lambda\leftarrow\max(0,\lambda+\eta_\lambda(J_c(\pi)-d))$, which raises the price of cost whenever the constraint is violated. The practical difficulty is that the coupled dynamics oscillate: the multiplier responds to violations only after they occur, the policy overshoots, and the last iterate can violate the constraint for long stretches even though the averaged iterates converge; adding proportional and derivative terms to the multiplier update (PID Lagrangian methods, Stooke et al., 2020) damps the oscillation. The laboratory shows both properties on a one-state problem with three actions of reward $(1,0.6,0.2)$ and cost $(1,0.3,0)$ and the bound $d=0.5$. The optimum mixes the first two actions with probabilities $0.286$ and $0.714$ for reward $0.7143$, and the optimal multiplier is the exchange rate $(1-0.6)/(1-0.3)=0.571$. Exact primal–dual gradient steps never settle: over the last 4,000 of 20,000 iterations the cost oscillates between $0.409$ and $0.637$ and the multiplier between 0 and $1.153$, while their averages, reward $0.7118$, cost $0.4969$ and multiplier $0.570$, are close to the optimum.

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

A **measurable gain** needs a measurement plan agreed before the work: the decision metric (yield, cost, time, success rate, safety events), the baseline policy (the current heuristic or human process, tuned fairly), the evaluation protocol (held-out scenarios in simulation, off-policy estimates with confidence intervals from logs, and finally a controlled online test or staged deployment with guardrail metrics), and the minimum effect size that would justify deployment given the costs. Reporting a gain in a simulator as if it were a gain in the domain is the most common overclaim in applied reinforcement learning; the claim must be stated for the setting in which it was measured.

## End-to-end pipelines: simulation, training, evaluation and deployment

A production-grade reinforcement-learning pipeline has the following stages, each with its own engineering.

**Simulation.** Throughput is the first constraint. Vectorised environments step many instances in one process; GPU-based simulators (Isaac Gym and its successors, MuJoCo's JAX backend MJX, and batched game engines) run thousands of environments in parallel on one device and keep observations on the GPU, avoiding transfer costs; EnvPool (Weng et al., 2022) provides fast batched C++ environments. Rendering is often the bottleneck for pixel observations, so resolution, renderer and batching are tuned, and some pipelines train a state-based teacher fast and then distil it into a pixel-based student. **The reality gap** between simulator and deployment is addressed by **domain randomisation** (Tobin et al., 2017), randomising textures, lighting, camera poses, masses, frictions and delays so that the real world looks like one more sample; automatic domain randomisation widens the ranges as the policy improves (OpenAI et al., 2019); **system identification** fits simulator parameters to real data; and small amounts of real data are used for fine-tuning or for validating the simulator.

Domain randomisation has a precise reading as robust or average-case optimisation. If $\xi$ denotes the simulator parameters (masses, frictions, latencies, textures) and $p(\xi)$ the randomisation distribution, training maximises $\mathbb{E}_{\xi\sim p}[J(\pi;\xi)]$; the real system is one value $\xi^\star$, and the policy transfers when $\xi^\star$ is typical under $p$ and the policy class can be good for all likely $\xi$ at once. Too narrow a distribution misses $\xi^\star$; too wide a distribution forces a conservative policy that is mediocre everywhere, because the policy cannot observe $\xi$ and must hedge. Policies with memory (recurrent or history-conditioned) can partly identify $\xi$ online and then act as if they knew it, which is why sim-to-real controllers trained with heavy randomisation are usually recurrent; system identification narrows $p$ around measured values, and automatic domain randomisation widens it only as fast as the policy can cope.

**Rollout and learning.** Architectures separate actors (which run environments and policy inference) from learners (which compute gradients), communicating trajectories and parameters; the policy lag this creates is corrected as described above. Throughput is measured in environment steps per second and learner updates per second, and the ratio between them (the replay ratio for off-policy methods) is a hyperparameter, not an accident of hardware. Replay buffers for images store compressed or deduplicated frames.

```python
N, h, w, stack = 1_000_000, 84, 84, 4
naive = N * 2 * stack * h * w                     # store obs and next_obs, each a stack of 4 uint8 frames
frames = N * h * w                                # store each frame once; stacks are index views
print("1M transitions of 84x84x4 uint8: naive %.1f GB, frame-deduplicated %.1f GB, float32 naive %.1f GB"
      % (naive / 1e9, frames / 1e9, 4 * naive / 1e9))
```

**Evaluation** runs on held-out scenarios, seeds and conditions, separate from those used for model selection, with the statistics of the next section, and includes stress tests (perturbed observations, delays, unseen layouts) and failure analysis by category.

**Deployment** adds requirements that research code rarely meets. **Latency**: the policy must act within the control period, which may require distilling a large policy into a small one, quantisation, or running a fast low-level controller under a slower high-level policy. **Safety**: a shield or safety layer, written as ordinary verified code, filters actions that violate hard constraints, and a fallback controller takes over on anomalies. **Staged rollout**: shadow mode (the policy proposes, the existing system acts, and proposals are logged and compared), then limited deployment with guardrail metrics and automatic rollback. **Monitoring**: distribution shift in observations, action statistics, intervention rates, and outcome metrics. **Reproducibility**: configuration, code version, simulator version, seeds and checkpoints (including optimiser state, replay state where relevant, and random-number-generator states) are recorded for every run, and sources of nondeterminism (GPU kernels, asynchronous actors, environment timing) are documented.

## Robust evaluation of reinforcement-learning algorithms

Reinforcement-learning results vary greatly across random seeds, and much of the literature's apparent progress has not survived careful re-evaluation. Henderson et al. (2018) showed that results depended on seeds, implementations and hyperparameters to a degree that could reverse conclusions, and that the common practice of reporting a few seeds was insufficient. Agarwal et al. (2021) analysed results on Atari 100k and other benchmarks and showed that point estimates from few runs were often unreliable, and recommended **interval estimates** by **stratified bootstrap** (resampling runs independently within each task), robust aggregate metrics such as the **interquartile mean** (IQM, the mean of the middle 50 percent of run–task scores, which is less sensitive to outliers than the mean and less statistically inefficient than the median), **performance profiles** (the fraction of runs above each score threshold, which show the whole distribution), and the **probability of improvement** of one algorithm over another; their library is called rliable.

The laboratory computes these for the augmentation experiment, treating it as a single task with ten runs per condition. The unaugmented agent's IQM is $0.304$ with a 95 percent interval of $[0.296, 0.323]$; the augmented agent's IQM is $0.706$ with an interval of $[0.626, 0.771]$; the paired per-seed difference averages $0.387$ with interval $[0.337, 0.433]$, and augmentation wins on all ten seeds. With an effect this large the conclusion is robust; with the effects typical of published improvements (a few points), the same procedure often yields intervals that include zero, which is the point of computing them.

```python
def iqm(x):
    x = np.sort(np.asarray(x).ravel()); n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return x[lo:hi].mean()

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

**Probability of improvement and how many seeds are needed.** The probability of improvement $P(X>Y)$, estimated for each task by the Mann–Whitney statistic over pairs of runs and averaged over tasks, answers the question practitioners actually ask ("how often does A beat B?") and is insensitive to the scale of the scores; rliable reports it with stratified-bootstrap intervals. In the augmentation experiment it is $1.000$, with a bootstrap interval of $[1.000,1.000]$, because every augmented run beats every unaugmented one; the statistic is most informative when the distributions overlap, where it says what fraction of head-to-head comparisons each method wins. Planning the number of seeds before running an experiment uses the same statistics in reverse. For a paired comparison with per-seed differences of standard deviation $s_\Delta$, a 95 percent interval has half-width about $1.96s_\Delta/\sqrt n$; to resolve an effect $\Delta$ with a half-width of $\Delta/2$ requires $n\approx(3.92s_\Delta/\Delta)^2$ seeds. With the standard deviation of the paired differences measured here ($s_\Delta=0.083$), the effect of $0.39$ is resolved by a single pair of seeds, but an effect of $0.05$ would need about 43 and an effect of $0.02$ about 266: the few-point improvements typical of published comparisons are not resolvable with the ten seeds this experiment used, which is the quantitative content of the warnings above.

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

A robust evaluation framework also controls the comparison itself. **Generalisation** is measured on held-out instances: Procgen (Cobbe et al., 2020) trains on a fixed set of procedurally generated levels and tests on unseen ones, revealing that agents overfit to training levels; the same principle applies to held-out scenes, objects, tasks and camera positions in robotics and to held-out websites or applications for computer-use agents. **Budgets are matched**: algorithms are compared at equal environment steps (sample efficiency) or equal compute (wall-clock or accelerator-hours), and the hyperparameter-tuning budget given to baselines is reported and comparable to the new method's. **Ablations** remove one component at a time to establish which part causes the gain. **Learning curves**, not only final scores, are reported, because methods differ in speed and stability. **Pre-registration of the evaluation protocol** within a team (which seeds, metrics, and held-out sets will decide the question) prevents the analysis from being chosen after seeing the results. Evaluation used for selecting hyperparameters or checkpoints is kept separate from the final evaluation, which is run once.

## PyTorch engineering for reinforcement learning

Reinforcement-learning code has performance characteristics unlike supervised training: small networks, many small operations, frequent switches between acting and learning, and data that originate in simulators. Efficient PyTorch practice includes keeping image observations as `uint8` until they are on the GPU and converting there; batching inference across vectorised environments instead of stepping one environment at a time; avoiding Python loops over time steps where a vectorised or scanned computation exists (advantage and return computations can be written as reverse scans); using `torch.compile` and CUDA graphs to cut the per-step launch overhead of small networks; pinning host memory for transfers; and profiling with `torch.profiler` before optimising. Mixed precision speeds up large encoders but requires care for value targets and log-probabilities, which are often kept in 32-bit precision. Multi-GPU learners use `DistributedDataParallel` or sharded data parallelism (Chapter 41), while actors run inference servers that batch requests from many environments. Determinism for debugging is obtained with fixed seeds, `torch.use_deterministic_algorithms(True)` where supported, single-threaded environment stepping, and recorded random-number-generator states; full determinism at scale is usually impossible, so variance is handled statistically. Checkpoints include optimiser state, normalisation statistics, and the random-number-generator states needed to resume a run faithfully. JAX is common in parts of the reinforcement-learning research community for fully vectorised environments and training loops (Chapter 47 compares frameworks), and a researcher should be able to read both.

Advantage computations illustrate the vectorisation rule. Generalised advantage estimation is a reverse recursion over time, $\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}$, which cannot be parallelised over $t$ by a naive cumulative sum, but it can be vectorised over environments, so the loop runs $T$ times instead of $T\times E$. A tempting closed form rescales by powers, $\hat A_t=(\gamma\lambda)^{-t}\sum_{k\ge t}(\gamma\lambda)^k\delta_k$, and computes the sum with one reversed cumulative sum; it is numerically unusable for long rollouts because $(\gamma\lambda)^{-T}$ overflows. The laboratory checks the vectorised recursion against a per-environment loop, with terminations, and shows that with $\gamma\lambda=0.9405$ the rescaling factor is already about $6\times10^6$ at $T=256$ (enough to destroy float32 precision in the sum) and infinite at $T=2048$. Associative-scan formulations (available in JAX, and implementable in PyTorch) do parallelise linear recurrences of this kind without the overflow, by composing affine maps rather than rescaling.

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

## Research practice and the research record

Interviews for research-scientist roles probe the candidate's own research in depth: the problem, why it mattered, what was tried and failed, what the key insight was, how the claims were tested, what the limitations are, and what the candidate would do next (Chapter 146 covers how to prepare these deep dives; Chapter 62 covers critique of research claims and proposal writing). A publication record at venues such as ICML, NeurIPS, ICLR, CVPR, ICCV and ECCV is evidence of the ability to complete research and survive peer review, but interviewers look past the list to whether the candidate can defend the methodology: seeds and intervals, baselines tuned fairly, ablations, held-out evaluation, compute budgets, and honesty about negative results. Being able to explain why an approach failed is as valuable as reporting a success.

**Translating research into practical systems** is a distinct skill. Research results are obtained under benchmark conditions that rarely match deployment: cheap resets, perfect state information, unlimited trials, rewards that are known exactly, and no latency or safety constraints. The translation work is to identify which assumptions the method depends on, reduce the method to the simplest version that retains the gain (removing components the ablations show are unnecessary), test it under deployment conditions (noisy sensors, delays, distribution shift, limited trials), estimate its compute and latency costs, and decide on the evidence whether it beats a well-engineered simpler alternative. A method that improves a benchmark by a few points but costs ten times the compute or fails under modest distribution shift is often not the right production choice, and saying so clearly is part of the job.

## The research frontier, 2025–2026

The research questions that interviews for these roles return to can be stated precisely, together with what is known and what is open. The summaries of 2025–2026 papers below come from their abstracts, project pages or blogs unless the chapter derives the result itself; they report the authors' own measurements.

**Scaling value-based and model-based agents.** For a decade, larger networks tended to make deep reinforcement learning less stable. Work in 2023–2025 showed that with normalisation, residual architectures, resets and adequate replay ratios, scaling helps: BBF on Atari 100k, SimBa (ICLR 2025) across continuous-control suites, and DreamerV3 (*Nature*, 2025), whose larger models improved both final performance and data efficiency. Classification losses for critics (Farebrother et al., 2024) are part of the same story. What is open is a predictive theory: which combination of normalisation, optimiser and replay ratio keeps plasticity at a given scale, and whether reinforcement learning has compute-optimal scaling laws comparable to those of language modelling.

**World models as simulators.** Pixel-space diffusion world models (DIAMOND) and large interactive video models (Chapter 157) can now generate plausible, controllable futures. The open problem is not visual fidelity but *policy-relevant accuracy*: whether imagined rewards and dynamics are right in the states a policy will visit, how to measure that, and how to keep policies from exploiting the model's errors (the pessimism argument above is the only general tool, and it needs calibrated uncertainty that large generative models do not yet supply).

**Sequence-level policy optimisation.** The 2025 revisions of GRPO (Dr. GRPO, DAPO, GSPO, truncated importance sampling for rollout mismatch, covariance-based entropy control) each fix a specific bias or variance problem derived in this chapter and in Chapter 36. They are mostly evaluated on text reasoning; their behaviour for vision-language models, where perception errors and reasoning errors share one reward, and for long agentic episodes, where rewards are sparse and episodes vary in length by orders of magnitude, is much less studied. Whether reinforcement learning with verifiable rewards adds capability or mainly sharpens the base distribution (Yue et al., 2025) is the central empirical question; the answer appears to depend on the base model, the amount of training and the evaluation's $k$, and clean experiments separating these are still few.

**Generators as policies.** Flow-GRPO and DanceGRPO made online RL practical for flow-matching image and video models. Reward models remain the weak point: they are themselves learned, they can be exploited, and evaluations of "no reward hacking" rely on other learned metrics. Video rewards (temporal consistency, physical plausibility, instruction following over time) are an open design problem.

**Embodied RL.** RL fine-tuning of VLAs in simulation (SimpleVLA-RL, RL4VLA) and advantage-conditioned learning from real experience (π\*0.6) moved embodied RL from small policies to foundation models in 2025. Open questions include how far simulation-trained gains transfer to real robots, how to estimate success rates with enough real trials to compare methods, how to obtain action likelihoods or substitutes for expressive action heads, and how to make exploration safe on hardware.

**Evaluation.** The statistical tools are mature (rliable, stratified bootstrap, probability of improvement), but large-model RL experiments are often run with one or a few seeds because each costs thousands of accelerator-hours. Methods for drawing reliable conclusions from few expensive runs (paired designs, shared randomness, sequential testing, variance reduction by control variates) are a practical research need.

## Worked design: online reinforcement learning for a multimodal computer-use agent

**Problem.** A vision-language model operates enterprise web applications (expense systems, ticketing, spreadsheets) from screenshots and accessibility trees to complete tasks such as "file this receipt under travel and submit it for approval". Supervised fine-tuning on human demonstrations reached a task success rate of about 40 percent on an internal evaluation; the goal is to raise it with online reinforcement learning and to show the gain is real.

**Environments.** Each application runs in a container with a database snapshot, so an episode can be reset to a known state in seconds; thousands of containers run in parallel on a cluster. Tasks are generated from templates with randomised data (names, amounts, dates) and verified by programmatic checks on the final database state, never on the screenshots, which makes the reward verifiable. Containers have no network access beyond the application, and actions with external effects (emails) are stubbed. Held-out applications and held-out task templates are reserved for evaluation.

**Algorithm.** Episodes last up to 30 actions with sparse terminal rewards. The policy samples a group of trajectories per task (a GRPO-style group of 8), each trajectory receives the outcome reward, and advantages are computed relative to the group, applied to all action tokens of the trajectory, with a KL penalty to the supervised model. Tasks are filtered by difficulty: those the current policy always or never solves are down-weighted, since with a group of 8 a task at 2 percent pass rate gives an informative group only 15 percent of the time. For long tasks, intermediate checks (the correct page reached, the form field filled) can be added as auxiliary rewards, but only with care: they are tested for hacking by inspecting trajectories that collect them without completing tasks.

**Infrastructure.** Rollouts are asynchronous: inference servers generate actions for many environments, and the trainer consumes completed trajectories, with a bound on staleness (policy lag of at most one or two versions) and importance corrections for the lag. Screenshots are stored compressed with each trajectory for debugging. Throughput targets are set in trajectories per hour and checked against the rollout budget needed for statistically meaningful improvements.

**Stability and monitoring.** The team logs reward by task category, KL to the reference, entropy of the action distribution, response length, the fraction of informative groups, and the rate of invalid actions. Entropy collapse and rising KL trigger investigation; reward that rises while held-out success does not signals overfitting to templates or verifier exploitation.

**Evaluation.** The decision metric is success on held-out applications and templates, with five attempts per task, reported as success rate with stratified bootstrap intervals over tasks, and $\mathrm{pass}^k$ for consistency. Comparisons are paired on the same tasks. Ablations remove the difficulty filter and the auxiliary rewards. A human review samples trajectories for unsafe or undesirable behaviour that the verifier does not see (deleting records to make a check pass, for example), and such behaviours become new checks.

**Deployment.** The policy is deployed first in assistive mode, proposing actions that a person approves, which also yields online data; autonomous mode is enabled per application once measured success and the rate of harmful actions meet thresholds agreed with the application owners. Monitoring tracks success, interventions and latency, and every action is logged for audit.

## Interview questions with model answers

**"Why is reinforcement learning from pixels so much less sample efficient than from states?"** The encoder must learn a representation from a scalar, bootstrapped, non-stationary signal; a large encoder overfits the few images seen early; single frames are partially observable; and approximation errors generalise unpredictably between visually similar states, sharpening the deadly triad. Augmentation, self-supervised objectives, pretrained encoders and world models each supply more signal or better inductive bias.

**"Why does random-shift augmentation help so much?"** Values in many control tasks are nearly invariant to small image translations, but a convolutional encoder with a fully connected head is not; augmentation supplies the invariance as data, multiplies the effective number of distinct training images, and regularises the critic. It hurts when the shifted information matters (absolute position) or when the augmentation removes task-relevant content.

**"How would you detect and fix instability in a PPO run?"** Log approximate KL, clip fraction, entropy, explained variance, value loss, gradient norms and return distributions. Large KL and clip fraction: reduce learning rate or epochs, or add KL early stopping. Negative explained variance: normalise returns or rewards, check GAE handling of truncation. Early entropy collapse: raise the entropy coefficient or check reward scale. Then verify with several seeds that the fix changes the distribution of outcomes, not one run.

**"RND or ICM for a game with a noisy television?"** RND. ICM rewards forward-model prediction error, which stays high for irreducible randomness; RND's target is a deterministic function of the observation, so its error falls with familiarity regardless of transition noise.

**"What is V-trace and when do you need it?"** An off-policy correction for actor–learner architectures with policy lag: truncated importance weights applied to a multi-step temporal-difference target. On-policy it reduces to the n-step return; truncation bounds variance at the cost of converging to the value of a policy between the behaviour and target policies.

**"Why does GRPO waste compute on very easy and very hard prompts?"** With binary rewards, a group whose members all succeed or all fail has zero advantage for every member, so it contributes no policy gradient. The informative fraction is $1-p^G-(1-p)^G$, small near $p=0$ and $p=1$. Filter or reweight prompts by difficulty, or use curricula.

**"How do you know your new algorithm is better?"** Many seeds per task, interval estimates by stratified bootstrap, robust aggregates such as IQM, performance profiles and probability of improvement; equal environment-step and compute budgets; equal tuning effort for baselines; ablations; held-out levels or scenes for generalisation; and a separate final evaluation not used for selection.

**"Your agent does well in simulation and poorly on the robot. What do you do?"** Characterise the gap: compare observation statistics, latencies, dynamics parameters and failure cases between simulation and reality. Use domain randomisation over the parameters found to differ, system identification for those that can be measured, real data for fine-tuning or for a residual model, and a safety layer and fallback controller during real trials. Evaluate on the robot with enough trials to estimate success with useful intervals.

**"How do you fine-tune a diffusion model toward a reward without destroying it?"** Use a KL regulariser to the pretrained model (or early stopping), held-out rewards and diversity metrics to detect over-optimisation, human evaluation, and if the reward is differentiable, consider direct backpropagation with truncation, while watching for adversarial exploitation of the reward model.

## Hard interview questions with worked answers

**Q1 (augmentation claim). "A paper reports that its contrastive objective improves pixel-based control by 15 percent over SAC from pixels. What would you check before believing that the contrastive objective is responsible?"** Whether the baseline used the same augmentation; if not, the gain may be the augmentation's, as later comparisons for CURL suggested. Check the number of seeds and intervals, whether the baseline's hyperparameters were tuned with similar effort, whether the comparison is at matched environment steps and compute, and whether an ablation removes only the contrastive loss while keeping everything else.

**Q2 (KL estimator). "Our KL penalty is sometimes negative and the training is noisy. Why?"** The $k_1=-\log r$ estimator is unbiased but takes negative values on individual samples and has high variance, so the penalty adds noise and can reward divergence on some samples. Use $k_3=(r-1)-\log r$, which is unbiased and non-negative, or compute the exact KL over the vocabulary at each position when it is affordable. In the laboratory, $k_1$ has a per-sample standard deviation of $0.201$ against $0.007$ for $k_3$ on a true KL of $0.020$.

**Q3 (scale). "The same hyperparameters work on one task and diverge on another whose rewards are a thousand times larger. Fix it without tuning per task."** Make the learning dynamics scale invariant: normalise rewards or returns by running statistics, use symlog targets with two-hot classification for the critic, or PopArt; normalise advantages; and use percentile-based return normalisation for the actor as in DreamerV3. Check that normalisation statistics are saved with checkpoints.

**Q4 (replay ratio). "Raising the replay ratio from 1 to 8 first improved sample efficiency, then performance plateaued below the baseline. What is happening and what would you try?"** Loss of plasticity from overfitting early data (primacy bias): the network fits early transitions and stops adapting. Try periodic resets of the last layers or the whole network while keeping the buffer, layer normalisation in the critic, larger networks, and ensembles; measure dormant-unit fractions and the critic's fit on fresh data to confirm the diagnosis.

**Q5 (evaluation). "Method A beats method B on 3 seeds per game across 26 games, with mean human-normalised score 0.42 against 0.38. Is A better?"** Not established. Mean scores are dominated by a few games with large normalised scores; use IQM with stratified bootstrap intervals over runs within games, performance profiles, and the probability of improvement. With three seeds per game, intervals are usually wide enough that differences of this size are not resolved; more seeds or a pre-registered analysis are needed.

**Q6 (multimodal reward hacking). "During RL on a grounding task rewarded by intersection over union, the model's boxes grow larger and the reward rises, but human raters say grounding got worse. Explain."** The reward is mis-specified: if the reward is computed only for matched predictions, or if the threshold is low, large boxes can increase partial overlap; or a format-parsing reward can be collected without correct boxes. Inspect high-reward samples, fix the reward (penalise false positives, require exact matching rules), add held-out human-checked evaluation, and monitor box-size statistics.

**Q7 (sim-to-real metric). "Your manipulation policy succeeds 92 percent of the time in simulation and 9 of 10 times on the robot. Your manager wants to announce a 90 percent real-world success rate."** Nine of ten gives a point estimate of 90 percent with a 95 percent Clopper–Pearson interval of roughly 55 to 100 percent; the claim is not supported. Run enough real trials across objects, positions and lighting to estimate success with a useful interval, report it with the interval and the conditions, and keep the held-out real-world protocol fixed before running it.

**Q8 (design). "Design an experiment to show that a pretrained video encoder improves a vision-based navigation policy."** Baselines: the same agent trained from scratch with augmentation and tuned with the same budget; the pretrained encoder frozen and fine-tuned; possibly an ImageNet-pretrained encoder. Metrics: success and path efficiency on held-out environments, learning curves against environment steps, IQM with stratified bootstrap over seeds and environments, and compute. Ablations: pretraining data domain and size. A result that could falsify the hypothesis: the from-scratch baseline matching the pretrained encoder at equal tuning, or gains disappearing on held-out environments.

**Q9 (V-trace fixed point). "With $\bar\rho=1$ and an actor that lags the learner, what does the V-trace critic converge to, and does lowering $\bar c$ change it?"** It converges to the value of $\pi_{\bar\rho}(a\mid x)\propto\min(\bar\rho\mu(a\mid x),\pi(a\mid x))$: setting the expected first correction to zero at every state gives the Bellman equation of that policy. With $\bar\rho=1$ this is $\min(\mu,\pi)$ renormalised, a policy between behaviour and target. $\bar c$ does not enter the fixed point; it changes only how fast the operator contracts (in the laboratory, 504 versus 573 iterations for $\bar c=1$ and $0.5$). If the bias matters, shorten the lag or raise $\bar\rho$ and accept more variance; Retrace avoids the bias for action values because its target uses the expectation under $\pi$ and truncates only the traces.

**Q10 (KL placement). "We use GRPO's $k_3$ KL term in the loss and the policy still drifts in a mode-seeking way. Is the KL term doing what we think?"** Differentiated with the sample held fixed, $k_3$ gives in expectation the gradient of the *forward* divergence $\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta)$, not of the reverse divergence it estimates; $k_2$ as a loss gives the reverse-KL gradient, and $k_1$ gives zero in expectation. The difference is second order near the reference and grows with drift. Decide which divergence you want; for the reverse KL, put $\beta\log(\pi_\theta/\pi_{\mathrm{ref}})$ into the per-token reward, use $k_2$ as the loss, or compute the exact KL over the vocabulary, and check the identity numerically on a small categorical model before trusting it at scale.

**Q11 (sharpening). "Our RL run raised pass@1 on a visual-math benchmark from 41 to 58 percent, but pass@64 fell. Is the model better?"** It is better at producing its preferred solution, and possibly worse at finding solutions it used to find occasionally. The entropy argument explains it: updates with positive covariance between log-probability and advantage reduce entropy, and with shared parameters the probability of rare strategies needed by hard problems falls (in the laboratory, pass@1 rises from 0.255 to 0.898 while pass@256 falls from 1.000 to 0.907). Report both, inspect the hard problems that became unsolvable, and try entropy-preserving changes (higher upper clip, covariance-based token selection, up-weighting informative hard prompts) or mixing in distillation data if new capabilities are the goal.

**Q12 (rollout mismatch). "Training reward climbs, then collapses after a switch to a faster inference engine; the weights are identical. Why?"** The sampler's token probabilities now differ from the trainer's (kernels, precision, sampling post-processing), so the update is off-policy without correction; with token ratios near 1 on average but heavy-tailed, a few tokens with large mismatch dominate the gradient. Log the sampler's log-probabilities, monitor the distribution of $\pi_{\mathrm{train}}/\pi_{\mathrm{sampler}}$ per token, apply truncated importance weights or reject sequences with extreme ratios, and consider sequence-level, length-normalised ratios as in GSPO, whose variance falls rather than grows with length.

**Q13 (self-prediction). "Our SPR-style auxiliary loss falls to near zero and the agent stops improving. What happened?"** A near-zero self-prediction loss is consistent with collapse: a constant or low-rank representation is trivially predictable. Check the rank and norm of the latents, whether the target branch really has stopped gradients and a slower (momentum) update, and whether the predictor is fast enough: in the linear analysis, the stop-gradient dynamics with an optimal predictor conserve $\Phi^\top\Phi$, while gradients through the target shrink it monotonically. Fix the gradient flow, normalise latents, and monitor effective rank as a training metric.

**Q14 (plasticity). "With a replay ratio of 16, our agent learns fast for 200,000 steps and then stalls; the critic loss is low. Diagnose."** A low critic loss on old data with stalled learning suggests the network fits the buffer but cannot follow new targets. Measure the dormant-unit fraction and feature effective rank over training; if dormant units rise and rank falls, apply resets of the last layers (keeping the buffer), shrink and perturb, layer normalisation, or continual reinitialisation of low-utility units, and compare at matched environment steps with several seeds. The laboratory shows the signature: normalised loss rising from 0.009 to 0.364 across tasks while dormant units go from 14 to 91 percent, reversed by shrink and perturb.

**Q15 (flow RL). "Why can't we apply DDPO directly to our rectified-flow image model, and what changes if we convert the sampler to an SDE?"** DDPO needs per-step action densities; a deterministic ODE sampler has none. Because the velocity determines the score, $\nabla\log p_t=-(x+(1-t)v)/t$, one can add noise with any schedule $\sigma_t$ and compensate in the drift so that every marginal is unchanged; each step becomes a Gaussian policy with a known log-density, so GRPO's ratios and clipping apply. The noise level is an exploration knob, training can use fewer steps than inference, and the reward model must still be guarded against over-optimisation with held-out rewards and diversity metrics.

**Q16 (advantage conditioning). "Explain why conditioning a VLA on a positive-advantage indicator improves it, and what can go wrong."** By Bayes' rule, the conditioned policy is the data policy restricted to actions with positive advantage; its expected advantage is non-negative everywhere, so by the performance-difference lemma it is at least as good as the data policy, while staying inside the data support. What can go wrong: the advantage estimates come from a learned value function, so errors label bad actions as good; an indicator that is almost always one or zero carries little information; and one step of improvement is limited (in the laboratory, 5.05 against 7.69 for greedy improvement), so the procedure must be iterated with fresh data, which is where real-robot cost and safety enter.

## Exercises

**Exercise 152.1.** Show that $k_3=(r-1)-\log r$ with $r=p(x)/q(x)$ and $x\sim q$ is an unbiased, non-negative estimator of $\mathrm{KL}(q\Vert p)$.

*Solution.* $\mathbb{E}_q[r]=\sum_xq(x)p(x)/q(x)=1$, so $\mathbb{E}_q[k_3]=\mathbb{E}_q[-\log r]=\mathbb{E}_q[\log(q/p)]=\mathrm{KL}(q\Vert p)$. Non-negativity follows from $\log r\le r-1$ for $r>0$.

**Exercise 152.2.** With binary rewards, group size $G$ and pass rate $p$, derive the probability that a group carries a policy-gradient signal, and find the group size needed for 50 percent informative groups at $p=0.05$.

*Solution.* A group is uninformative if all rewards are equal: probability $p^G+(1-p)^G$. Informative: $1-p^G-(1-p)^G$. At $p=0.05$ the term $p^G$ is negligible, so solve $0.95^G\le0.5$: $G\ge\log0.5/\log0.95=13.5$, so $G=14$.

**Exercise 152.3.** Verify that V-trace reduces to the n-step return when $\pi=\mu$ and $\bar\rho,\bar c\ge1$.

*Solution.* All weights are 1, so $v_s=V(x_s)+\sum_{t=s}^{s+n-1}\gamma^{t-s}\delta_t$ with $\delta_t=r_t+\gamma V(x_{t+1})-V(x_t)$. The sum telescopes: the $V$ terms cancel except $-V(x_s)$ and $\gamma^nV(x_{s+n})$, giving $v_s=\sum_{t=s}^{s+n-1}\gamma^{t-s}r_t+\gamma^nV(x_{s+n})$.

**Exercise 152.4.** A replay buffer must hold 2 million transitions of 3 by 128 by 128 colour observations with a frame stack of 3. Estimate memory naively and with frame deduplication, in bytes.

*Solution.* One frame is $3\cdot128\cdot128=49{,}152$ bytes. Naive storage of observation and next observation, each a stack of 3 frames: $2\cdot10^6\cdot2\cdot3\cdot49{,}152\approx590$ GB. Storing each frame once: $2\cdot10^6\cdot49{,}152\approx98$ GB. Compression (for example PNG or JPEG per frame, or storing in a lower resolution) reduces this further at decoding cost.

**Exercise 152.5.** Explain why random-network-distillation bonuses do not suffer from the noisy-TV problem while forward-prediction curiosity does, and describe a situation where RND still misleads exploration.

*Solution.* RND's target is a deterministic function of the current observation, so repeated exposure to a noisy television's images reduces prediction error on that distribution of images. Forward-model curiosity predicts the next observation, which is unpredictable for a random source, so its error never falls. RND can still mislead when observations keep changing without being meaningful (procedurally varied backgrounds, clocks, counters), since every new image looks novel; normalising observations, using learned features that ignore irrelevant variation, or masking such regions helps.

**Exercise 152.6.** Two algorithms are compared on 10 tasks with 5 seeds each. Describe the stratified bootstrap for the IQM difference and say what is resampled.

*Solution.* In each bootstrap replicate, for each task independently and for each algorithm, draw 5 runs with replacement from that task's 5 runs; compute each algorithm's IQM over the resulting 50 run–task scores and take the difference. Repeat thousands of times and take percentiles. Tasks are not resampled, because the claim is about this fixed set of tasks; runs are, because seed variability is the uncertainty being estimated.

**Exercise 152.7.** A policy is evaluated on a real robot for 40 trials and succeeds 34 times; the old controller succeeded 30 times in 40 trials under the same conditions. Is the new policy better? Design a better comparison.

*Solution.* The success rates are 85 and 75 percent. Treating the trials as independent samples, Fisher's exact test gives a two-sided p-value of about 0.40 for these counts, so the improvement is not established. Pair the trials (the same object, position and lighting for both policies), which allows McNemar's test on discordant pairs and removes condition variability; increase the number of trials; and fix the protocol in advance.

**Exercise 152.8.** In DreamerV3's two-hot encoding with bin centres $b_k$, show that the expected bin value equals the encoded scalar, and explain why classification over bins gives gradients independent of the target's scale.

*Solution.* For $b_k\le y<b_{k+1}$, weights $1-w$ and $w$ with $w=(y-b_k)/(b_{k+1}-b_k)$ give $(1-w)b_k+wb_{k+1}=b_k+w(b_{k+1}-b_k)=y$. The cross-entropy gradient with respect to the logits is the difference between predicted and target probabilities, bounded in magnitude by 1 whatever the value of $y$, whereas the squared-error gradient grows with the error's magnitude.

**Exercise 152.9.** Show that the V-trace fixed point is $V^{\pi_{\bar\rho}}$ and that it does not depend on $\bar c$.

*Solution.* The expected total correction is $(I-\gamma M)^{-1}d$ with $d(x)=\sum_a\min(\bar\rho\mu,\pi)(r+\gamma\mathbb{E}V'-V(x))$ and $M$ the trace-weighted transition matrix, which is invertible for $\gamma<1$; so $V$ is fixed if and only if $d=0$. Dividing $d(x)=0$ by $\sum_a\min(\bar\rho\mu,\pi)$ gives the Bellman equation of $\pi_{\bar\rho}$, whose unique solution is $V^{\pi_{\bar\rho}}$. $\bar c$ enters only $M$, hence the rate of convergence, not the condition $d=0$.

**Exercise 152.10.** Derive the pseudo-count formula from $\rho_n=\hat N/\hat n$ and $\rho'_n=(\hat N+1)/(\hat n+1)$, and show that it returns $N+\tfrac12$ for the Krichevsky–Trofimov estimator over $K$ symbols.

*Solution.* Substituting $\hat N=\rho_n\hat n$ into the second equation gives $\hat n=(1-\rho'_n)/(\rho'_n-\rho_n)$ and $\hat N=\rho_n(1-\rho'_n)/(\rho'_n-\rho_n)$. For KT, $\rho_n=(N+\tfrac12)/(n+K/2)$ and $\rho'_n=(N+\tfrac32)/(n+1+K/2)$; then $\rho'_n-\rho_n=(n+K/2-N-\tfrac12)/((n+K/2)(n+1+K/2))$ and $1-\rho'_n=(n+K/2-N-\tfrac12)/(n+1+K/2)$, so $\hat N=N+\tfrac12$.

**Exercise 152.11.** In the linear self-predictive model, show that $d(\Phi^\top\Phi)/dt=0$ under the stop-gradient dynamics with an optimal predictor, and compute $d(\Phi^\top\Phi)/dt$ when gradients flow through the target.

*Solution.* The normal equations give $\Phi^\top(\Phi W^*-P\Phi)=0$, so both terms of $\Phi^\top\dot\Phi+\dot\Phi^\top\Phi$ vanish when $\dot\Phi=-(\Phi W^*-P\Phi)W^{*\top}$. With the extra term $+P^\top(\Phi W^*-P\Phi)$ in $\dot\Phi$, the derivative is $\Phi^\top P^\top(\Phi W^*-P\Phi)+(\cdot)^\top=-2(P\Phi)^\top(I-\Pi_\Phi)P\Phi\preceq0$, using $\Phi W^*=\Pi_\Phi P\Phi$.

**Exercise 152.12.** Using the identities in the section on KL penalties, compute the expected gradient of $\beta k_3$ as a loss when $\pi_{\mathrm{ref}}$ is uniform over $K$ tokens, and say what it does to a policy that has collapsed onto one token.

*Solution.* $\mathbb{E}[\nabla k_3]=\nabla\mathrm{KL}(\pi_{\mathrm{ref}}\Vert\pi_\theta)=-\tfrac1K\sum_a\nabla\log\pi_\theta(a)$; for a softmax, $-\tfrac1K\sum_a(e_a-\pi)=\pi-\tfrac1K\mathbf 1$. Gradient descent moves $\theta$ along $\tfrac1K\mathbf 1-\pi$, lowering the dominant token's logit and raising the others: the forward KL penalises tokens that the reference covers and the policy neglects, so it pushes a collapsed policy back toward coverage, whereas the reverse KL's gradient for the same policy is weighted by $\pi$ and is weak on the neglected tokens.

**Exercise 152.13.** For the rectified-flow interpolation, prove $\mathbb{E}[\varepsilon\mid x_t]=x_t+(1-t)v(x_t,t)$ and deduce the score.

*Solution.* Conditioning $x_t=(1-t)x_0+t\varepsilon$ on $x_t$ gives $x_t=(1-t)\mathbb{E}[x_0\mid x_t]+t\mathbb{E}[\varepsilon\mid x_t]$; the definition $v=\mathbb{E}[\varepsilon\mid x_t]-\mathbb{E}[x_0\mid x_t]$ gives $\mathbb{E}[x_0\mid x_t]=\mathbb{E}[\varepsilon\mid x_t]-v$. Substituting, $x_t=\mathbb{E}[\varepsilon\mid x_t]-(1-t)v$. Given $x_0$, $x_t$ is Gaussian with mean $(1-t)x_0$ and covariance $t^2I$, so Tweedie's formula gives $\nabla\log p_t(x)=-\mathbb{E}[\varepsilon\mid x_t=x]/t=-(x+(1-t)v)/t$.

**Exercise 152.14.** A CMDP has one state, actions with rewards $(1,0)$ and costs $(1,0)$, and bound $d=0.3$. Find the optimal policy, the optimal multiplier, and show that no deterministic policy is optimal.

*Solution.* Choosing action 1 with probability $p$ gives reward $p$ and cost $p$; the optimum is $p=0.3$, reward $0.3$. The deterministic policies give $(1,1)$, infeasible, or $(0,0)$, feasible with reward 0. Any $\lambda$ makes $\mathcal{L}$ linear in $p$ with slope $1-\lambda$; for the mixed optimum to maximise $\mathcal{L}$ the slope must be zero, so $\lambda^*=1$, at which every $p$ maximises the Lagrangian and the constraint selects $p=0.3$. This indifference is also why primal–dual iterates oscillate around the optimum.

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
