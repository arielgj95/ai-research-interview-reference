# Bandits, exploration, and online learning

Suppose two versions of a headline are available. Each time a reader arrives, you choose one version and observe whether that reader clicks. You see the result only for the headline you showed. If you send most traffic to the current favorite, you can get more clicks now, but you may learn too little about the other choice. This is a bandit problem. Each choice is called an arm because of the analogy to the lever of a slot machine. The simplest model assumes that showing a headline does not change how future readers respond.

## The stochastic multi-armed bandit

### Setting and regret

There are $K$ arms. Pulling arm $a$ at round $t$ yields a reward $r_t$ drawn independently from a distribution with mean $\mu_a$, unknown to the learner. Let $\mu^\ast=\max_a\mu_a$ and the gap $\Delta_a=\mu^\ast-\mu_a$. A policy chooses $a_t$ based on past observations. Its (pseudo-)regret after $T$ rounds is the expected shortfall relative to always playing the best arm:

```math
\mathcal{R}_T=T\mu^\ast-\mathbb{E}\Big[\sum_{t=1}^T\mu_{a_t}\Big]=\sum_a\Delta_a\thinspace \mathbb{E}[N_a(T)],
```

where $N_a(T)$ counts the pulls of arm $a$. The second form, the regret decomposition, says that regret is the sum over suboptimal arms of how often each is pulled, weighted by how bad it is. A good algorithm pulls each suboptimal arm only as often as needed to be confident it is suboptimal. Regret linear in $T$ means the learner never stops making mistakes; the goal is sublinear regret, so that the average regret per round tends to zero.

### Naive strategies

**Pure exploitation** (always play the arm with the best empirical mean) can lock onto a suboptimal arm forever after an unlucky early draw: linear regret.

**Explore-then-commit** pulls each arm $m$ times, then commits to the empirical best. With two arms of gap $\Delta$ and 1-sub-Gaussian rewards, the probability of committing to the wrong arm is at most $\exp(-m\Delta^2/4)$ by Hoeffding's inequality (Chapter 3), since the difference of two empirical means of $m$ samples each has variance proxy $2/m$. The regret is about $m\Delta+T\Delta\exp(-m\Delta^2/4)$, minimized at $m\approx\frac{4}{\Delta^2}\log\frac{T\Delta^2}{4}$, giving regret $O(\frac{1}{\Delta}\log(T\Delta^2))$. It requires knowing $\Delta$ and $T$ in advance; with $m$ chosen without knowing $\Delta$, the worst-case regret is $O(T^{2/3})$.

**$\epsilon$-greedy** explores uniformly with probability $\epsilon$. With constant $\epsilon$, it pulls each suboptimal arm about $\epsilon T/K$ times, so regret is linear. With a decaying schedule $\epsilon_t=\min(1,cK/(d^2t))$ and $0< d\le\min_{a:\Delta_a>0}\Delta_a$, regret is logarithmic for a sufficiently large $c$ under the original bounded-reward assumptions (Auer, Cesa-Bianchi, and Fischer, 2002), but the schedule requires knowledge of the gaps, and exploration is undirected: a clearly bad arm is explored as often as a promising one.

### Upper confidence bounds

An empirical mean of $0.7$ from ten observations does not carry the same evidence as a mean of $0.7$ from ten thousand. An upper confidence bound adds a bonus that decreases as we collect more observations from the arm. UCB1 tries each of the $K$ arms once and then chooses the arm with the largest index

```math
U_a(t)=\hat\mu_{a,N_a(t-1)}+\sqrt{\frac{2\log t}{N_a(t-1)}}.
```

Here $N_a(t-1)$ counts the pulls through round $t-1$, and $\hat\mu_{a,n}$ is the average of the first $n$ rewards from arm $a$. The term under the square root uses the natural logarithm. It makes a lightly sampled arm worth trying even if its observed mean is somewhat lower.

**Worked example.** At round $100$ an arm pulled nine times has empirical mean $0.50$. Another arm pulled ninety times has mean $0.65$. The first index is $0.50+\sqrt{2\log(100)/9}\approx1.51$. The second is $0.65+\sqrt{2\log(100)/90}\approx0.97$. UCB1 chooses the first arm. The index is a decision score, so it can exceed one even when all rewards are in $[0,1]$.

**Why the number of inferior pulls is logarithmic.** Assume independent rewards in $[0,1]$ from a fixed distribution for each arm. Conceptually, give each arm a sequence of draws in advance and reveal the next draw each time it is selected. Hoeffding's inequality for the average of the first $n$ draws of an arm gives

```math
P\big(\hat\mu_{a,n}-\mu_a\ge b\big)\le e^{-2nb^2},
\qquad
P\big(\mu_a-\hat\mu_{a,n}\ge b\big)\le e^{-2nb^2}.
```

With $b=\sqrt{2\log(t)/n}$, each probability is at most $t^{-4}$ for a fixed $n$. The count actually used is random and depends on past rewards. To control its error at round $t$, bound the probability that the inequality fails for *any* of the at most $t-1$ counts. The union bound makes each relevant one-sided error probability at most $t^{-3}$.

Fix an optimal arm $`a^*`$ and a suboptimal arm $a$ with gap $`\Delta_a=\mu^*-\mu_a>0`$. If neither the optimal arm's lower-tail error nor $a$'s upper-tail error occurs, then $`U_{a^*}(t)\ge\mu^*`$ and $U_a(t)\le\mu_a+2\sqrt{2\log(t)/N_a(t-1)}$. If $N_a(t-1)>8\log(T)/\Delta_a^2$ for a horizon $T\ge t$, the latter index is strictly below $`\mu^*`$. Hence a pull of $a$ past that count requires one of the two error events. Summing their probabilities over rounds gives a constant, since $\sum_{t\ge2}2t^{-3}$ converges. Including initialization and rounding,

```math
\mathbb E[N_a(T)]\le \frac{8\log T}{\Delta_a^2}+O(1).
```

Each draw of $a$ then contributes $\Delta_a$ to expected regret, so the gap-dependent contribution is at most $8\log T/\Delta_a+O(\Delta_a)$. A bound without gaps follows by choosing a cutoff $h>0$. All arms of gap at most $h$ cost at most $Th$ in total, because we pull one arm per round. Each larger-gap arm costs at most $8\log T/h+O(1)$. Balancing $Th$ with $8K\log T/h$ gives $O(\sqrt{KT\log T})$ regret for $2\le K\le T$. If there are as many arms as rounds or more, the trivial bounded-reward estimate $\mathcal R_T\le T$ is sufficient.

### The lower bound

Lai and Robbins (1985) proved that no algorithm can do much better. For any consistent algorithm (one whose regret is $o(T^p)$ for every $p>0$ on every instance),

```math
\liminf_{T\to\infty}\frac{\mathbb{E}[N_a(T)]}{\log T}\ge\frac{1}{D_{\mathrm{KL}}(\nu_a\Vert\nu^\ast)}
```

for every suboptimal arm, where $D_{\mathrm{KL}}(\nu_a\Vert\nu^\ast)$ is the KL divergence between the arm's reward distribution and that of the optimal arm (more precisely, the infimum over distributions in the model class with mean above $\mu^\ast$). Since $D_{\mathrm{KL}}$ between Bernoullis with nearby means behaves like $\Delta^2/(2\mu(1-\mu))$, logarithmic regret with a $1/\Delta$ dependence is unavoidable. The intuition: to stop pulling arm $a$, the learner must rule out the possibility that $a$ is actually the best, and distinguishing the two hypotheses requires a number of samples inversely proportional to their KL divergence. KL-UCB, which builds confidence bounds from the KL divergence rather than from Hoeffding, attains this lower bound exactly for Bernoulli rewards. The worst-case minimax lower bound is $\Omega(\sqrt{KT})$.

### Thompson sampling

Thompson sampling (Thompson, 1933) is Bayesian: maintain a posterior over each arm's mean, sample a mean from each posterior, and play the arm with the largest sample. For Bernoulli rewards with Beta priors, the posterior of arm $a$ after $S_a$ successes and $F_a$ failures is $\mathrm{Beta}(1+S_a,1+F_a)$ (Chapter 4), so each round requires $K$ Beta samples and one argmax. An arm is played with exactly the posterior probability that it is the best arm (probability matching). Uncertain arms produce widely spread samples and are occasionally chosen; arms confidently known to be bad almost never are. Thompson sampling achieves the Lai-Robbins lower bound for Bernoulli bandits (Agrawal and Goyal, 2012; Kaufmann et al., 2012), often performs better than UCB empirically, handles delayed and batched feedback gracefully (randomization diversifies a batch of decisions made before feedback arrives), and extends naturally to structured problems whenever a posterior can be sampled, approximately through ensembles or Laplace approximations for neural models.

### Choose from the same observation history

Arm A has seven successes in ten pulls. Arm B has one success in two pulls. A greedy rule chooses A because $7/10>1/2$. With probability $\epsilon$, an $\epsilon$-greedy rule instead samples uniformly between both arms. With $\epsilon=0.1$, its overall probability of choosing B is $0.1/2=0.05$.

For UCB1 use the empirical mean plus $\sqrt{2\log t/n_a}$, where $n_a$ counts pulls of that arm and $t=12$ counts completed pulls. A scores about $0.7+0.705=1.405$ and B scores about $0.5+1.576=2.076$, so UCB chooses B. These are comparison scores. They can exceed one. For Thompson sampling, a uniform $\mathrm{Beta}(1,1)$ prior gives posteriors $\mathrm{Beta}(8,4)$ and $\mathrm{Beta}(2,2)$. Their means are $8/12$ and $2/4$, but Thompson sampling compares one draw from each. If this round draws 0.61 and 0.82, it chooses B. A later draw may choose A even with the same observations.

### Bandits versus A/B testing

An A/B test (Chapter 4) allocates traffic equally to estimate the effect precisely, accepting the cost of showing the worse variant to half the users; a bandit shifts traffic toward the better variant as evidence accumulates, minimizing that cost but producing less precise estimates of the worse arm and biased, adaptively collected data that require care for valid inference. The choice depends on whether the goal is learning the difference (inference, long-term decision) or earning during the experiment (regret, short-lived options such as headlines). Best-arm identification is the pure-exploration variant: find the best arm with confidence $1-\delta$ using as few samples as possible, without caring about reward during exploration; successive elimination and LUCB solve it with sample complexity about $\sum_a\Delta_a^{-2}\log(1/\delta)$.

## Contextual bandits

### Setting

At each round the learner observes a context $x_t$ (a user's features, a query), chooses an action, and observes only the reward of that action. The best action depends on the context. Contextual bandits sit between bandits and full RL: actions do not affect future contexts, so there is no long-term credit assignment, but feedback is partial, unlike supervised learning, where the label reveals the reward of every action. Recommendation, ad selection, and personalization are typically contextual bandit problems.

### LinUCB

Assume the expected reward is linear in known features of the context-action pair, $\mathbb{E}[r\mid x,a]=\theta^\top\phi(x,a)$ (or, in the disjoint version, one parameter vector per arm, $\theta_a^\top x$). Estimate $\theta$ by ridge regression on the observed pairs: with $A_t=\lambda I+\sum_s\phi_s\phi_s^\top$ and $b_t=\sum_sr_s\phi_s$, $\hat\theta_t=A_t^{-1}b_t$. Under sub-Gaussian noise, $\theta$ lies with high probability in the confidence ellipsoid $\lbrace\theta:\Vert\theta-\hat\theta_t\Vert_{A_t}\le\beta_t\rbrace$, with $\beta_t$ growing like $\sqrt{d\log t}$ (Abbasi-Yadkori, Pál, and Szepesvári, 2011). The optimistic value of an action is the maximum of $\theta^\top\phi$ over the ellipsoid, which by Cauchy-Schwarz in the $A_t$ inner product is

```math
\mathrm{UCB}(x,a)=\hat\theta_t^\top\phi(x,a)+\beta_t\sqrt{\phi(x,a)^\top A_t^{-1}\phi(x,a)}.
```

The bonus is large for feature directions rarely seen, which is exploration directed by the geometry of the data. Regret is $\tilde O(d\sqrt T)$, independent of the number of actions. $A_t^{-1}$ is updated in $O(d^2)$ per round with the Sherman-Morrison formula (Chapter 1). Linear Thompson sampling samples $\tilde\theta\sim\mathcal{N}(\hat\theta_t,v^2A_t^{-1})$ and acts greedily on it. With neural features, the last layer can be treated linearly (neural-linear bandits), or ensembles can approximate posterior sampling.

### Learning from logged bandit data

Deployed systems log $(x,a,r,\mu(a\mid x))$ from a logging policy $\mu$. Evaluating a new policy $\pi$ offline uses inverse propensity scoring,

```math
\hat V_{\mathrm{IPS}}(\pi)=\frac1n\sum_i\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i,
```

which is unbiased when $\mu$ covers $\pi$'s actions and the logged propensities are correct. Its variance is large when the policies differ, so clipped weights, self-normalized estimators, and doubly robust estimators combining IPS with a reward model are used (Chapter 4). Training a policy to maximize such an estimate is counterfactual risk minimization; the importance weights must be clipped or the variance penalized, or the learner chases high-variance estimates. Logging propensities is essential: without them, logged data cannot be debiased, and a deterministic logging policy provides no information about the actions it never takes.

### Weight a logged slate and wait for its outcome

A **slate** is the ordered list displayed together. If a logging policy puts A in the first position with probability $1/2$, then puts B second with probability $1/5$ given that choice, the probability of showing exactly $(A,B)$ is $(1/2)(1/5)=1/10$. For a target policy that always shows $(A,B)$ in that context, a matching row gets importance weight 10. Showing the same items in the opposite order gets weight zero. Item-position propensities can support narrower estimands such as a position-specific click effect under the corresponding exposure assumptions. The reward for a whole list can depend on interactions between its items.

Define the reward before reading the logs. For a purchase within seven days, a row only two days old with no purchase is pending, while an eight-day-old row with no purchase is an observed zero. Either evaluate a mature cohort or explicitly model censoring. For self-normalized IPS, divide weighted rewards by the sum of the weights. If two mature matching rows have rewards $(1,0)$ and logged probabilities $(0.1,0.9)$, the result is $10/(10+10/9)=0.9$. If no row matches a deterministic target, the denominator is zero and this estimate is undefined. If the logging policy never shows some slate the target would display, collecting more data under the same logging policy cannot fill that gap.

## Adversarial bandits and online learning

### Prediction with expert advice

Remove all stochastic assumptions: at each round, an adversary chooses a loss $\ell_t(i)\in[0,1]$ for each of $N$ experts, the learner picks a distribution $p_t$ over experts, suffers expected loss $p_t^\top\ell_t$, and then observes all losses (full information). Regret compares with the best single expert in hindsight:

```math
\mathcal{R}_T=\sum_{t=1}^Tp_t^\top\ell_t-\min_i\sum_{t=1}^T\ell_t(i).
```

The Hedge (multiplicative weights) algorithm keeps weights $w_t(i)=\exp\big(-\eta\sum_{s< t}\ell_s(i)\big)$ and plays $p_t\propto w_t$. With $\eta=\sqrt{8\log N/T}$, its regret is at most $\sqrt{(T/2)\log N}$.

*Proof sketch.* Track the potential $W_t=\sum_iw_t(i)$. On one hand, $\log(W_{T+1}/W_1)\ge-\eta L^\ast-\log N$, where $L^\ast$ is the best expert's total loss, since $W_{T+1}$ is at least that expert's weight. On the other hand, $`\log(W_{t+1}/W_t)=\log\mathbb{E}_{i\sim p_t}[e^{-\eta\ell_t(i)}]\le-\eta p_t^\top\ell_t+\eta^2/8`$ by Hoeffding's lemma. Summing and combining, $\eta\sum_tp_t^\top\ell_t-\eta L^\ast\le\log N+\eta^2T/8$; dividing by $\eta$ and optimizing $\eta$ gives the bound. $\square$

Regret grows only logarithmically in the number of experts, so one can compete with an exponentially large class. Multiplicative weights underlies AdaBoost (Chapter 9, where examples are the "experts" and the booster reweights them), approximate solutions of linear programs and zero-sum games (two players running no-regret algorithms converge, in average play, to a Nash equilibrium, a lens on GAN training in Chapter 23), and online portfolio selection.

### Adversarial bandits: EXP3

With bandit feedback in the adversarial setting, the learner sees only the loss of the arm it played. EXP3 (Auer et al., 2002) runs Hedge on importance-weighted loss estimates $\hat\ell_t(i)=\ell_t(i)\mathbf 1[a_t=i]/p_t(i)$, which are unbiased for the true losses. For this claim the loss vector must be fixed before the learner draws the current action, conditional on the history. Given that vector, the estimate equals $\ell_t(i)/p_t(i)$ with probability $p_t(i)$ and zero otherwise. The mean is $\ell_t(i)$ and the second moment is $\ell_t(i)^2/p_t(i)$, giving variance $\ell_t(i)^2(1/p_t(i)-1)$. For unit loss at probability $0.01$, the estimate is usually zero and occasionally 100, with variance 99. [Auer et al., The Nonstochastic Multiarmed Bandit Problem](https://epubs.siam.org/doi/abs/10.1137/S0097539701398375) Their variance, of order $1/p_t(i)$, costs a factor $\sqrt K$: EXP3's regret is $O(\sqrt{TK\log K})$, against $O(\sqrt{T\log N})$ with full information. Adversarial algorithms are robust to nonstationarity and manipulation; stochastic algorithms are more efficient when their assumptions hold.

### Online convex optimization

In online convex optimization, the learner picks $w_t$ in a convex set, an adversary reveals a convex loss $f_t$, and regret is measured against the best fixed $w$ in hindsight. Online gradient descent, $w_{t+1}=\Pi(w_t-\eta_t\nabla f_t(w_t))$, achieves regret $O(GD\sqrt T)$ for gradients bounded by $G$ and a set of diameter $D$ (Zinkevich, 2003), and $O(\frac{G^2}{\mu}\log T)$ for $\mu$-strongly convex losses. Follow-the-regularized-leader, $w_{t+1}=\arg\min_w\sum_{s\le t}f_s(w)+R(w)/\eta$, unifies Hedge (entropic regularizer on the simplex), online gradient descent (Euclidean regularizer), and AdaGrad (adaptive, data-dependent regularizer, Chapter 5), whose adaptive step sizes originated in this analysis. Online-to-batch conversion turns low regret into generalization: averaging the iterates of an online learner run on i.i.d. data gives a predictor whose expected risk exceeds the best in class by at most $`\mathcal{R}_T/T`$, which is how SGD's single-pass generalization guarantees are often proved.

## Exploration in deep reinforcement learning

Bandit principles transfer to RL, with the complication that exploration must reach states, not just try actions. Count-based bonuses add $\beta/\sqrt{N(s,a)}$ to rewards, the RL analogue of UCB, with sample-efficiency guarantees in tabular MDPs (UCB-VI, optimistic value iteration). For large state spaces, pseudo-counts derived from a density model generalize counts to similar states (Bellemare et al., 2016). Random network distillation (RND; Burda et al., 2019) uses the prediction error of a network trained to match a fixed random network's outputs on visited states as a novelty bonus: error stays high on unfamiliar states. Curiosity methods reward the prediction error of a learned dynamics model in a learned feature space (ICM; Pathak et al., 2017). Prediction-error bonuses are vulnerable to the "noisy TV" problem: a source of irreducible randomness (a screen showing random images) stays unpredictable forever and attracts the agent indefinitely; RND is less affected because its target is deterministic, and learning-progress or information-gain bonuses, which reward reducible uncertainty, address it in principle. Posterior-sampling approaches (bootstrapped DQN, which trains an ensemble of Q-heads and follows one sampled head per episode) bring Thompson sampling's deep, temporally consistent exploration to RL. Entropy regularization (Chapter 30) encourages randomness, which is not the same as directed exploration: it does not seek information, only avoids premature commitment.

## Mechanisms in depth: what the guarantees assume

The algorithms above are short, but each guarantee depends on how the data were collected. Interviewers often probe exactly these points: why a confidence interval for an adaptively sampled arm needs extra care, how a lower bound is proved rather than recited, why off-policy estimators blow up, and why the mean reward of an arm in a bandit log is biased even when every reward is honest. This section derives those facts on examples small enough to enumerate.

### Concentration when the sample size is random

Hoeffding's inequality concerns a fixed number $n$ of independent draws. In a bandit, the number of pulls $N_a(t)$ is chosen by the algorithm after seeing earlier rewards, so the empirical mean $\hat\mu_a$ is not an average of a fixed number of draws. Applying Hoeffding with $n=N_a(t)$ as if that count were fixed is a common error.

The standard repair uses a *reward table*. Imagine that, before the game starts, nature writes an infinite independent sequence $X_{a,1},X_{a,2},\ldots$ for every arm, and the $j$-th pull of arm $a$ reveals $X_{a,j}$. The algorithm's choices decide only how far down each column it reads. The mean of the first $s$ entries, $\bar X_{a,s}$, is an average of a fixed number of independent draws, so Hoeffding applies to it for each fixed $s$. A union bound over $s=1,\ldots,t$ then gives

```math
P\Big(\exists s\le t:\ |\bar X_{a,s}-\mu_a|>\sqrt{\tfrac{\log(2t/\delta)}{2s}}\Big)\le\delta
```

for rewards in $[0,1]$. On the complementary event the bound holds in particular at the random index $s=N_a(t)$. The price is the extra $\log t$ inside the square root, which is why UCB's bonus contains $\log t$ rather than a constant. Time-uniform ("anytime") confidence sequences improve the $\log t$ to an iterated logarithm, but they also must account for the random stopping index; a fixed-$`n`$ interval evaluated at a data-dependent $n$ is not valid in general.

### The data in a bandit log are biased even when every reward is honest

Take two arms with Bernoulli rewards of mean $0.5$. Pull each arm once; then pull once more the arm whose observed reward was higher, breaking ties in favour of arm 1. Estimate $\mu_1$ by the sample mean of arm 1's pulls. Enumerate the four equally likely first-round outcomes $(r_1,r_2)$:

| $(r_1,r_2)$ | Arm 1 pulled again? | $\mathbb E[\hat\mu_1\mid r_1,r_2]$ |
|---|---|---:|
| $(1,0)$ | yes | $0.75$ |
| $(0,1)$ | no | $0$ |
| $(1,1)$ | yes (tie) | $0.75$ |
| $(0,0)$ | yes (tie) | $0.25$ |

The expected estimate is $(0.75+0+0.75+0.25)/4=0.4375$, below the true mean $0.5$. The mechanism is that an arm with an unlucky early reward is sampled less, so its low estimate is not corrected by later draws, while a lucky high estimate is sampled further and regresses toward the truth. Optimistic and greedy algorithms therefore tend to produce negatively biased sample means for the arms they abandon (Nie et al., 2018). This matters when bandit logs are reused for reporting effect sizes: the arm that "lost" looks worse than it is. Remedies include inverse-propensity weighting with the known allocation probabilities, holding out a uniformly randomized slice of traffic, or estimators designed for adaptive data.

### How the Lai-Robbins lower bound is actually proved

The key identity is the *divergence decomposition*. Let $\nu$ and $\nu'$ be two bandit instances that differ only in the distribution of arm $a$, and let $P_\nu$ and $P_{\nu'}$ be the laws of the full history of actions and rewards over $T$ rounds under a fixed algorithm. Writing the history's likelihood as a product of policy terms and reward terms, the policy terms are identical under both instances and cancel in the likelihood ratio, leaving one reward factor for each pull of arm $a$. Taking expectations under $\nu$,

```math
D_{\mathrm{KL}}(P_\nu\Vert P_{\nu'})=\mathbb E_\nu[N_a(T)]\thinspace D_{\mathrm{KL}}(\nu_a\Vert\nu'_a).
```

Choose $`\nu'_a`$ with mean strictly above $\mu^\ast$, so arm $a$ is uniquely optimal under $\nu'$. Assume the algorithm is uniformly efficient, meaning that on each fixed instance its expected regret is $o(T^b)$ for every $b>0$. On $\nu$, each pull of $a$ costs a fixed positive gap, so $\mathbb E_\nu N_a(T)=o(T^b)$. On $\nu'$, each pull of a different arm costs a fixed positive gap, so $\mathbb E_{\nu'}[T-N_a(T)]=o(T^b)$.

Let $E$ be the event $N_a(T)\le T/2$, and write $p=P_\nu(E)$ and $q=P_{\nu'}(E)$. For any fixed $0< b<1$, Markov's inequality gives $1-p=o(T^{b-1})$ and $q=o(T^{b-1})$. Replacing the whole history by the indicator of $E$ can only decrease KL divergence, so

```math
D_{\rm KL}(P_\nu\Vert P_{\nu'})\ge p\log\frac{p}{q}+(1-p)\log\frac{1-p}{1-q}\ge p\log\frac1q-\log2.
```

The second inequality uses that the entropy of a binary probability is at most $\log2$ and $-(1-p)\log(1-q)\ge0$. Since $p$ tends to one and $\log(1/q)\ge (1-b)\log T$ for sufficiently large $T$, the limiting lower bound on $D_{\rm KL}(P_\nu\Vert P_{\nu'})/\log T$ is at least $1-b$. Let $b$ decrease to zero and substitute the divergence decomposition. For each such alternative of finite positive KL divergence,

```math
\liminf_{T\to\infty}\frac{\mathbb E_\nu N_a(T)}{\log T}\ge
\frac{1}{D_{\rm KL}(\nu_a\Vert\nu'_a)}.
```

The strongest bound takes the infimum of the divergence over alternatives that make arm $a$ optimal. For an interior Bernoulli problem with $\mu^\ast<1$, approach that boundary from above, giving $\mathrm{kl}(\mu_a,\mu^\ast)$ in the denominator. [Lai and Robbins, Asymptotically Efficient Adaptive Allocation Rules](https://doi.org/10.1016/0196-8858(85)90002-8).

The minimax $\Omega(\sqrt{KT})$ bound uses the same identity with a different construction. In an instance where all arms have mean $1/2$, some arm $a$ satisfies $\mathbb E[N_a(T)]\le T/K$. Raise only that arm's mean by $\Delta$. The KL divergence between the two history laws is at most of order $(T/K)\Delta^2$, which stays bounded when $\Delta=\sqrt{K/T}$. The algorithm then cannot reliably tell the instances apart, so in one of them it plays a suboptimal arm a constant fraction of the time and loses about $T\Delta=\sqrt{KT}$. The argument explains the meaning of the bound: the hard instances have gaps just small enough to be invisible with the number of samples an algorithm can afford to spend on each arm.

### Thompson sampling as probability matching

For two Bernoulli arms with posteriors $\mathrm{Beta}(3,1)$ and $\mathrm{Beta}(1,1)$ (arm 1 has two successes and no failures, arm 2 is untried), Thompson sampling plays arm 2 with probability $P(\theta_2>\theta_1)$. With $\theta_1\sim\mathrm{Beta}(3,1)$, whose CDF is $x^3$, and $\theta_2$ uniform,

```math
P(\theta_2>\theta_1)=\int_0^1 x^3\thinspace dx=\frac14.
```

The untried arm is still played a quarter of the time, and this probability falls automatically as arm 1's posterior concentrates. No exploration parameter was chosen; the amount of exploration is the posterior probability that exploring is right. The same feature is a weakness when the prior is wrong: a prior that confidently excludes good arms suppresses exploration, and an overconfident posterior from a misspecified likelihood (for example, ignoring that conversion rates drift over the week) explores too little. In nonstationary problems, discounting old observations or using a sliding window keeps the posterior from collapsing on stale evidence.

Randomization also makes Thompson sampling convenient with delayed or batched feedback. When 10,000 decisions must be made before any reward arrives, a deterministic UCB index assigns every one of them to the same arm, while posterior samples spread them in proportion to current uncertainty. Batched UCB variants exist, but they must add diversity explicitly.

### Why importance weighting is unbiased and why its variance explodes

For one context, a logging policy $\mu$ and a target policy $\pi$, the IPS term $w r$ with $w=\pi(a)/\mu(a)$ has expectation

```math
\mathbb E_{a\sim\mu}[w\thinspace r(a)]=\sum_a\mu(a)\frac{\pi(a)}{\mu(a)}r(a)=\sum_a\pi(a)r(a),
```

provided $\mu(a)>0$ wherever $\pi(a)>0$. Its second moment is $\sum_a\pi(a)^2\mathbb E[r^2\mid a]/\mu(a)$, so actions that the target favours but the logger rarely takes dominate the variance.

A worked example: the logger chooses action 2 with probability $0.2$, the target always chooses it, and its reward is Bernoulli with mean $0.6$. The weight is 5 on logged action-2 rows and 0 elsewhere. The per-sample variance of the IPS term is $5\times0.6-0.6^2=2.64$, compared with $0.24$ for on-policy samples, so about eleven times as many logged rows are needed for the same precision. The effective sample size $(\sum_iw_i)^2/\sum_iw_i^2$ has expectation near $0.2n$ here: only the rows where the logger happened to agree with the target carry information.

The *doubly robust* estimator adds a reward model $\hat q$:

```math
\hat V_{\mathrm{DR}}=\frac1n\sum_i\Big[\sum_a\pi(a\mid x_i)\hat q(x_i,a)+w_i\big(r_i-\hat q(x_i,a_i)\big)\Big].
```

For a fixed reward model, or one fitted on data separate from the evaluation row, the correction term with correct propensities has conditional expectation $\sum_a\pi(a\mid x)(q(x,a)-\hat q(x,a))$, which exactly cancels the model's error, so the estimator is unbiased for any $\hat q$. If instead the propensities are wrong but $\hat q=q$, the correction has mean zero and the estimator is again unbiased; this is the "double" robustness. When $\hat q$ is accurate, the residuals $r-\hat q$ are small and the variance falls well below plain IPS. Neither property helps when the logger never takes an action the target needs: no reweighting recovers information about actions with zero logging probability, and the model's extrapolation is then untested.

Self-normalized IPS uses $\sum_iw_ir_i/\sum_iw_i$ on a sample with positive total weight. Since the normalized weights are nonnegative and sum to one, the estimate stays between the smallest and largest observed rewards. Changing the fixed denominator $n$ to a random one introduces finite-sample bias. It can reduce sampling variance, but a tiny or zero total weight is still evidence of limited agreement between the logger and the target. For a deterministic target, rows where the logger chose a different action have zero weight. Agreement rows keep their inverse logging propensities.

**Practice.** Two agreement rows have rewards 1 and 0, and their logging propensities were $0.1$ and $0.9$. The estimator gives $(10\cdot1+(1/0.9)\cdot0)/(10+1/0.9)=0.9$. The unweighted mean of the same rows is $0.5$. The two calculations coincide if all agreement rows have the same propensity. If no row agrees, the self-normalized estimate is undefined, and the sample does not provide an estimate by this method. [Swaminathan and Joachims, The Self-Normalized Estimator for Counterfactual Learning](https://papers.neurips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html).

### EXP3's variance and the role of explicit exploration

The importance-weighted loss estimate $\hat\ell_t(i)=\ell_t(i)\mathbf 1[a_t=i]/p_t(i)$ is unbiased, with second moment $\ell_t(i)^2/p_t(i)$. Hedge's analysis contains a second-order term $\eta\sum_ip_t(i)\hat\ell_t(i)^2$, whose expectation is $\eta\sum_i\ell_t(i)^2\le\eta K$ thanks to the cancellation $p_t(i)\cdot1/p_t(i)$. This is where the factor $K$ enters and why the regret becomes $\sqrt{TK\log K}$. The original EXP3 also mixes in uniform exploration with rate $\gamma$ to keep every $p_t(i)\ge\gamma/K$; later analyses showed the loss-based estimator does not need this mixing for expected regret, but high-probability bounds use biased, implicitly explored estimators (EXP3-IX) because the variance of $1/p_t(i)$ is otherwise uncontrolled in the tail.

### A worked design question: headline selection with delayed clicks

An interviewer asks for a bandit to choose among eight headlines for a news article that is popular for about six hours. The decision horizon is short, so regret matters more than a precise estimate of every headline: a bandit is appropriate. Clicks arrive with a delay of a few minutes and the traffic is large, so decisions are made in batches; Thompson sampling with Beta posteriors handles this naturally. Click rates drift with the time of day and audience mix, so the posterior should discount old data, or the model should include time features. Because the article's lifetime is short, the prior should borrow strength from past headlines (an empirical-Bayes prior on click rates) rather than starting at uniform.

The follow-ups test the earlier subsections. If the newsroom wants to report "headline 3 beat headline 5 by 20 percent", the adaptive log is biased and the losing arm is under-sampled; a small uniformly randomized slice, or inverse-propensity estimates with the logged allocation probabilities, supports that claim. If the team later wants to evaluate a new personalized policy offline, the logged Thompson-sampling probabilities are the propensities, and they must have been recorded at decision time: recomputing them afterwards from a changed posterior gives wrong weights. If click-through is a proxy for reading the article, the reward should be checked against downstream engagement, because a bandit optimizes exactly the reward it is given.

### Executable bandit checks

```python
# Bandit derivation checks: adaptive-sampling bias, divergence identities, DR unbiasedness.
def bandit_derivation_checks():
    import numpy as np
    from itertools import product
    # Exact enumeration of the two-round greedy example.
    total = 0.
    for r1, r2 in product([0, 1], repeat=2):
        again = r1 >= r2
        mean = (r1 + 0.5) / 2 if again else r1      # E[(r1 + r)/2] with r ~ Bernoulli(0.5)
        total += mean / 4
    assert np.isclose(total, 0.4375)
    # Probability matching for Beta(3,1) against Beta(1,1).
    from scipy.integrate import quad
    assert abs(quad(lambda x: x**3, 0, 1)[0] - 0.25) < 1e-12   # P(theta2 > theta1) = E[F1(theta2)]
    # IPS variance in the worked example, by exact expectation.
    mu, pi, q = np.array([.8, .2]), np.array([0., 1.]), np.array([.3, .6])
    w = pi / mu
    second = (mu * w**2 * q).sum()                  # E[(w r)^2] with Bernoulli rewards
    assert np.isclose(second - (pi @ q)**2, 2.64)
    # Doubly robust: unbiased with a wrong reward model and correct propensities.
    qhat = np.array([.9, .1])
    dr = sum(mu[a] * ((pi @ qhat) + w[a] * (q[a] - qhat[a])) for a in range(2))
    assert np.isclose(dr, pi @ q)
    # ... and with wrong propensities but a correct model.
    wrong_w = pi / np.array([.5, .5])
    dr2 = sum(mu[a] * ((pi @ q) + wrong_w[a] * (q[a] - q[a])) for a in range(2))
    assert np.isclose(dr2, pi @ q)
    # EXP3 second moment: sum_i p_i E[hat l_i^2] = sum_i l_i^2.
    p, loss = np.array([.7, .2, .1]), np.array([.4, .9, 1.])
    assert np.isclose(sum(p[i] * p[i] * (loss[i] / p[i])**2 for i in range(3)), (loss**2).sum())
    print('Bandits: adaptive mean', total, 'IPS variance', second - (pi @ q)**2,
          'DR estimate', dr)
bandit_derivation_checks()
```

The enumeration and exact expectations confirm the worked numbers. The lower-bound arguments are proof sketches whose rigorous versions are in Lattimore and Szepesvári (2020); no simulation can establish them.

## Theory in depth: optimal indices, Bayesian optimality, structure and exploration in MDPs

The earlier sections prove UCB1's and Hedge's bounds and the lower bounds that frame them. An expert is also expected to know the algorithms that close the gaps (KL-UCB, MOSS), why Thompson sampling works, what the Bayes-optimal policy is and when it is computable (the Gittins index), how pure exploration differs from regret minimization, how the linear-bandit bound is proved, how contextual bandits reduce to regression, the core online-convex-optimization proofs, and what is known about exploration in MDPs and with language models. Laboratories use their own generators and names prefixed `t31_`.

### Closing the gaps: KL-UCB and MOSS

UCB1 is optimal in order but not in constant. Its bonus comes from Hoeffding's inequality, which treats every Bernoulli arm as if it had variance $\frac14$; Pinsker's inequality, $\mathrm{kl}(p,q)\ge2(p-q)^2$, shows that this replaces the true divergence $\mathrm{kl}(\mu_a,\mu^\ast)$ in the Lai–Robbins bound by the smaller $2\Delta_a^2$, so UCB1 over-explores, most of all when means are near 0 or 1, where $\mathrm{kl}\gg2\Delta^2$. **KL-UCB** (Garivier and Cappé, 2011) uses the divergence itself:

```math
U_a(t)=\max\Big\lbrace q\in[\hat\mu_a,1]:\ N_a(t)\thinspace\mathrm{kl}(\hat\mu_a,q)\le\log t+c\log\log t\Big\rbrace ,
```

computed by bisection. A suboptimal arm keeps being played only while $U_a\ge\mu^\ast$, that is while $N_a\thinspace\mathrm{kl}(\hat\mu_a,\mu^\ast)\le\log t$ approximately, so it is pulled about $\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ times, which is exactly the Lai–Robbins rate; Garivier and Cappé prove that the regret's leading constant matches the lower bound for Bernoulli rewards (cited from the paper). **MOSS** (Audibert and Bubeck, 2009) removes the extra $\sqrt{\log T}$ in UCB1's worst-case bound: with the bonus $\sqrt{\max(\log(T/(KN_a)),0)/N_a}$, which switches off for arms pulled more than $T/K$ times, its regret is $O(\sqrt{KT})$, matching the minimax lower bound up to a constant, at the price of knowing $T$.

The laboratory uses five Bernoulli arms with small means (0.10, 0.07, 0.05, 0.05, 0.03), the regime where Hoeffding is loosest. Averaged over 20 runs of 20,000 rounds, UCB1's regret is $444.2$, MOSS's $150.6$ and KL-UCB's $87.2$. The Lai–Robbins expression $\sum_a\Delta_a\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ is $132.0$; KL-UCB lies below it because the bound is asymptotic and the lower-order terms are negative at this horizon.

```python
# KL-UCB and MOSS against UCB1 on Bernoulli arms with small means (20 runs in parallel).
import numpy as np
def t31_klucb_checks():
    mus = np.array([0.10, 0.07, 0.05, 0.05, 0.03]); K, T, M = len(mus), 20000, 20
    def kl(p, q):
        p = np.clip(p, 1e-12, 1 - 1e-12); q = np.clip(q, 1e-12, 1 - 1e-12)
        return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    def klucb_index(phat, n, t):
        lo, hi = phat.copy(), np.ones_like(phat); bound = np.log(t) / n      # largest q with n kl(phat, q) <= log t
        for _ in range(25):
            mid = (lo + hi) / 2; ok = kl(phat, mid) <= bound; lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
        return lo
    out = {}; rows = np.arange(M)
    for name in ("UCB1", "MOSS", "KL-UCB"):
        r = np.random.default_rng(3101); n = np.zeros((M, K)); s = np.zeros((M, K)); reg = np.zeros(M)
        U = r.random((T, M))
        for t in range(1, T + 1):
            if t <= K: a = np.full(M, t - 1)
            else:
                ph = s / n
                if name == "UCB1": idx = ph + np.sqrt(2 * np.log(t) / n)
                elif name == "MOSS": idx = ph + np.sqrt(np.maximum(np.log(T / (K * n)), 0) / n)
                else: idx = klucb_index(ph, n, t)
                a = idx.argmax(1)
            n[rows, a] += 1; s[rows, a] += U[t - 1] < mus[a]; reg += mus.max() - mus[a]
        out[name] = reg.mean()
    lr = sum((mus.max() - m) / kl(m, mus.max()) for m in mus[1:]) * np.log(T)
    return out, lr
t31_kl, t31_lr = t31_klucb_checks()
print("mean regret over 20 runs at T = 20,000: " + ", ".join("%s %.1f" % kv for kv in t31_kl.items()) + "; Lai-Robbins asymptote sum Delta/kl * log T = %.1f" % t31_lr)
```

### Why Thompson sampling works: the information ratio

Russo and Van Roy (2016) analyse Thompson sampling in the Bayesian setting, where the regret is averaged over a prior on the instance. Let $A^\ast$ be the (random) optimal action, $\Delta_t=\mathbb E_t[\mu_{A^\ast}-\mu_{A_t}]$ the expected regret at round $t$ given the history, and $I_t=I_t(A^\ast;(A_t,Y_t))$ the mutual information between the optimal action and the next action–observation pair, both conditional on the history. The *information ratio* is $\Gamma_t=\Delta_t^2/I_t$: the squared regret paid per unit of information gained about which action is best.

**Theorem.** If $\Gamma_t\le\Gamma$ for all $t$, then $\mathbb E\big[\sum_{t\le T}\Delta_t\big]\le\sqrt{\Gamma\thinspace H(A^\ast)\thinspace T}$, where $H(A^\ast)\le\log K$ is the prior entropy of the optimal action.

*Proof.* $\mathbb E\sum_t\Delta_t=\mathbb E\sum_t\sqrt{\Gamma_tI_t}\le\sqrt\Gamma\thinspace\mathbb E\sum_t\sqrt{I_t}\le\sqrt{\Gamma T\thinspace\mathbb E\sum_tI_t}$ by Cauchy–Schwarz. By the chain rule of mutual information, $\mathbb E\sum_tI_t=I(A^\ast;\text{history})\le H(A^\ast)$. $\square$

The algorithmic content is in bounding $\Gamma$. For Thompson sampling on a $K$-armed bandit with rewards in $[0,1]$, Russo and Van Roy show $\Gamma\le K/2$ (the proof uses probability matching, $P_t(A_t=a)=P_t(A^\ast=a)$, Pinsker's inequality and Cauchy–Schwarz), giving Bayesian regret at most $\sqrt{\frac12KT\log K}$; for linear bandits $\Gamma\le d/2$. The same framework explains when Thompson sampling is wasteful: it never plays an action that it believes cannot be optimal, even if that action is very informative, and *information-directed sampling* (Russo and Van Roy, 2018) instead chooses the action distribution that minimizes the information ratio directly. In the frequentist setting, Agrawal and Goyal (2012, 2017) proved that Thompson sampling with Beta priors attains the Lai–Robbins constant for Bernoulli bandits and $O(\sqrt{KT\log T})$ worst-case regret (cited from the papers).

The laboratory computes the information ratio of Thompson sampling exactly, by numerical integration, for 173 two-armed Beta posteriors (27 others are so concentrated that the ratio is numerically 0/0): the largest value is $0.492$, below the bound $K/2=1$. A simulation of 4,000 bandits drawn from a uniform prior with $K=5$ and $T=1{,}000$ gives Bayesian regret $16.9\pm0.2$ against the bound $\sqrt{\frac12KT\log K}=63.4$.

```python
# Thompson sampling: the information ratio of a two-armed Beta-Bernoulli posterior, and Bayesian regret against
# the Russo-Van Roy bound sqrt(K T log(K) / 2).
import numpy as np
from math import lgamma
def t31_information_ratio(a1, b1, a2, b2, n=4000):
    x = (np.arange(n) + 0.5) / n
    def beta_pdf(a, b): return np.exp((a - 1) * np.log(x) + (b - 1) * np.log(1 - x) + lgamma(a + b) - lgamma(a) - lgamma(b)) / n
    f1, f2 = beta_pdf(a1, b1), beta_pdf(a2, b2); F2 = np.cumsum(f2) - f2 / 2; F1 = np.cumsum(f1) - f1 / 2
    p1 = (f1 * F2).sum(); p2 = 1 - p1                           # P(arm 1 is best), P(arm 2 is best)
    if min(p1, p2) < 1e-4: return None                          # nearly certain posteriors: ratio is 0/0
    m1, m2 = (f1 * x).sum(), (f2 * x).sum()
    e1_best1 = (f1 * x * F2).sum() / p1; e2_best2 = (f2 * x * F1).sum() / p2        # E[theta_i | i is best]
    e1_best2 = (m1 - p1 * e1_best1) / p2; e2_best1 = (m2 - p2 * e2_best2) / p1      # E[theta_i | other is best]
    regret = p1 * e1_best1 + p2 * e2_best2 - (p1 * m1 + p2 * m2)                      # TS plays arm i w.p. p_i
    kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
    info = p1 * (p1 * kl(e1_best1, m1) + p2 * kl(e1_best2, m1)) + p2 * (p1 * kl(e2_best1, m2) + p2 * kl(e2_best2, m2))
    return regret ** 2 / info
def t31_ts_checks():
    r = np.random.default_rng(3102)
    ratios = [x for x in (t31_information_ratio(*(1 + r.integers(0, 30, 4))) for _ in range(200)) if x is not None]
    K, T, M = 5, 1000, 4000
    theta = r.random((M, K)); a = np.ones((M, K)); b = np.ones((M, K)); reg = np.zeros(M); rows = np.arange(M)
    for t in range(T):
        arm = r.beta(a, b).argmax(1); y = r.random(M) < theta[rows, arm]
        a[rows, arm] += y; b[rows, arm] += 1 - y; reg += theta.max(1) - theta[rows, arm]
    return max(ratios), len(ratios), reg.mean(), reg.std() / np.sqrt(M), np.sqrt(0.5 * K * T * np.log(K))
t31_gmax, t31_nvalid, t31_breg, t31_bse, t31_bound = t31_ts_checks()
print("largest information ratio of Thompson sampling over %d two-armed posteriors: %.3f (bound K/2 = 1)" % (t31_nvalid, t31_gmax))
print("Bayesian regret of Thompson sampling, K=5, T=1000, uniform prior: %.1f +- %.1f; bound sqrt(K T log K / 2) = %.1f" % (t31_breg, t31_bse, t31_bound))
assert t31_gmax <= 1.0 and t31_breg < t31_bound
```

### The Bayes-optimal bandit and the Gittins index

If the arms' parameters have a prior and future rewards are discounted by $\gamma$, maximizing the expected discounted reward is a well-defined MDP whose state is the vector of posteriors, one per arm (a *Bayes-adaptive* MDP; Chapter 32). Its state space grows combinatorially with the number of arms, so solving it directly is hopeless beyond two or three. **Gittins' theorem** (Gittins, 1979) says that it need not be solved jointly: each arm's posterior state $x$ has an index

```math
\nu(x)=\sup_{\tau\ge1}\frac{\mathbb E\big[\sum_{t< \tau}\gamma^tr_t\mid x\big]}{\mathbb E\big[\sum_{t< \tau}\gamma^t\mid x\big]},
```

the best achievable discounted reward rate from that arm alone, optimized over stopping times $\tau$, and the Bayes-optimal policy plays the arm with the largest index. Equivalently, $\nu(x)$ is the per-step retirement reward $\lambda$ at which one is indifferent between pulling the arm (with the option to retire later) and retiring forever for $\lambda/(1-\gamma)$; this *calibration* turns the index into a one-arm dynamic program solved for a range of $\lambda$. *Proof idea (Weber, 1992).* Charge each arm a "prevailing charge" equal to the lowest index it has reached so far; then the charges of each arm are a fair price (an arm's discounted net gain under its charges is zero in expectation), and playing the highest index collects the charges in the order that maximizes their discounted sum, because charges are non-increasing per arm and discounting favours collecting large charges first. The theorem needs independent arms whose states change only when played, geometric discounting and an infinite horizon; it fails for finite undiscounted horizons, for arms that evolve while resting (restless bandits, for which Whittle's index is a heuristic) and for correlated arms, which is one reason Thompson sampling and UCB, with their regret guarantees, are used instead. The index also quantifies the value of information: an untried arm's index exceeds its posterior mean.

The laboratory computes Gittins indices for Beta posteriors with $\gamma=0.8$ by calibration on a grid of 2,001 retirement rewards. The uniform prior $\mathrm{Beta}(1,1)$ has index $0.6415$ although its mean is $0.5$; $\mathrm{Beta}(2,1)$ has $0.7600$ and $\mathrm{Beta}(1,2)$ $0.4430$. A two-armed Bayes-optimal dynamic program, solved jointly over both posteriors with truncation at 40 pulls, chooses the same arm as the index rule in all 478 posterior pairs with up to eight pulls whose indices differ by more than the grid resolution. Against a known arm of mean 0.6, the Bayes-discounted reward over 40 steps from the uniform prior is $3.0973$ for the index policy, against $2.9996$ for greedy play and $2.9857$ for Thompson sampling: greedy play never tries the unknown arm, whose mean 0.5 is below 0.6, and Thompson sampling explores without accounting for discounting.

```python
# The Gittins index for Beta-Bernoulli arms by calibration, checked against Bayes-optimal dynamic programming,
# and the Bayes-discounted reward of Gittins, Thompson sampling and greedy play.
import numpy as np
from functools import lru_cache
def t31_gittins_checks():
    g, N = 0.8, 60                                               # discount; truncation depth of the one-arm problem
    lam = np.linspace(0, 1, 2001)                                 # retirement rewards per step
    # One-arm retirement problem: V(a, b; lam) = max(lam / (1-g), p (1 + g V(a+1, b)) + (1-p) g V(a, b+1)).
    index = {}; nxt = None
    for n in range(N, -1, -1):                                   # n = number of pulls so far; a = 1 + successes
        a = np.arange(1, n + 2)[:, None]; b = (n + 2 - a); p = a / (a + b)
        if nxt is None: cont = np.maximum(lam, p) / (1 - g)      # beyond the truncation: act myopically forever
        else: cont = p * (1 + g * nxt[1:]) + (1 - p) * g * nxt[:-1]
        V = np.maximum(lam / (1 - g), cont)
        for i, ai in enumerate(a[:, 0]):                         # index = smallest lam at which retiring is optimal
            index[(int(ai), int(n + 2 - ai))] = lam[np.argmax(lam / (1 - g) >= cont[i] - 1e-12)]
        nxt = V
    # Bayes-optimal play of two arms by dynamic programming over both posteriors, truncated at 40 total pulls.
    Dmax = 40
    @lru_cache(maxsize=None)
    def W(a1, b1, a2, b2):
        p1, p2 = a1 / (a1 + b1), a2 / (a2 + b2)
        if a1 + b1 + a2 + b2 - 4 >= Dmax: return max(p1, p2) / (1 - g)
        q1 = p1 * (1 + g * W(a1 + 1, b1, a2, b2)) + (1 - p1) * g * W(a1, b1 + 1, a2, b2)
        q2 = p2 * (1 + g * W(a1, b1, a2 + 1, b2)) + (1 - p2) * g * W(a1, b1, a2, b2 + 1)
        return max(q1, q2)
    agree = total = 0
    for n1 in range(0, 9):
        for n2 in range(0, 9 - n1):
            for s1 in range(n1 + 1):
                for s2 in range(n2 + 1):
                    a1, b1, a2, b2 = 1 + s1, 1 + n1 - s1, 1 + s2, 1 + n2 - s2
                    if abs(index[(a1, b1)] - index[(a2, b2)]) < 2e-3: continue      # within grid resolution
                    p1, p2 = a1 / (a1 + b1), a2 / (a2 + b2)
                    q1 = p1 * (1 + g * W(a1 + 1, b1, a2, b2)) + (1 - p1) * g * W(a1, b1 + 1, a2, b2)
                    q2 = p2 * (1 + g * W(a1, b1, a2 + 1, b2)) + (1 - p2) * g * W(a1, b1, a2, b2 + 1)
                    total += 1; agree += (q1 > q2) == (index[(a1, b1)] > index[(a2, b2)])
    # Bayes-discounted reward from the uniform prior: one known arm (mean 0.6) against one unknown arm.
    r = np.random.default_rng(3103); M, H = 200000, 40
    theta = r.random(M); a = np.ones(M); b = np.ones(M); val = {"Gittins": 0.0, "Thompson": 0.0, "greedy": 0.0}
    ginv = np.array([[index.get((int(x), int(y)), 0.0) for y in range(1, 62)] for x in range(1, 62)])
    for name in val:
        a[:] = 1; b[:] = 1; tot = np.zeros(M); U = np.random.default_rng(3104).random((H, M))
        for t in range(H):
            if name == "Gittins": pull = ginv[a.astype(int) - 1, b.astype(int) - 1] > 0.6
            elif name == "Thompson": pull = r.beta(a, b) > 0.6
            else: pull = a / (a + b) > 0.6
            y = U[t] < theta
            tot += g ** t * np.where(pull, y, 0.6); a += pull & y; b += pull & ~y
        val[name] = tot.mean()
    return index[(1, 1)], index[(2, 1)], index[(1, 2)], agree, total, val
t31_g11, t31_g21, t31_g12, t31_agree, t31_tot, t31_val = t31_gittins_checks()
print("Gittins indices at discount 0.8: Beta(1,1) %.4f, Beta(2,1) %.4f, Beta(1,2) %.4f (posterior means 0.5, 0.667, 0.333)" % (t31_g11, t31_g21, t31_g12))
print("index policy agrees with two-armed Bayes-optimal DP in %d of %d posterior pairs" % (t31_agree, t31_tot))
print("known arm 0.6 vs unknown Beta(1,1) arm, Bayes-discounted reward over 40 steps: " + ", ".join("%s %.4f" % kv for kv in t31_val.items()))
assert t31_agree == t31_tot and t31_g11 > 0.5
```

### Best-arm identification

When the goal is to identify the best arm with confidence $1-\delta$ using as few samples as possible (A/B tests with early stopping, model selection), the relevant lower bound is different from Lai–Robbins. **Theorem (Garivier and Kaufmann, 2016).** For any $\delta$-correct strategy, $\mathbb E_\mu[\tau]\ge T^\ast(\mu)\thinspace\mathrm{kl}(\delta,1-\delta)$, where

```math
T^\ast(\mu)^{-1}=\sup_{w\in\Delta_K}\ \inf_{\lambda\in\mathrm{Alt}(\mu)}\ \sum_aw_a\thinspace\mathrm{KL}(\mu_a,\lambda_a),
```

$\mathrm{Alt}(\mu)$ is the set of instances with a different best arm, and $\mathrm{kl}(\delta,1-\delta)\approx\log(1/\delta)$. The proof uses the same divergence decomposition as Lai–Robbins: any $\delta$-correct strategy must accumulate enough information, weighted by its sampling proportions $w$, to rule out the closest alternative. The optimal proportions $w^\ast$ solve the inner max–min, and **track-and-stop** samples so as to track the plug-in estimate of $w^\ast$ and stops when a generalized-likelihood-ratio statistic exceeds a threshold of order $\log(1/\delta)$; it is asymptotically optimal as $\delta\to0$. For two Gaussian arms with variance $\sigma^2$ and gap $\Delta$, $w^\ast=(\frac12,\frac12)$, the closest alternative puts both means at their average, and $T^\ast=8\sigma^2/\Delta^2$. Kaufmann, Cappé and Garivier (2016) showed that the fixed-confidence and fixed-budget versions can have different complexities (abstract read). Regret minimization and identification conflict: an algorithm with logarithmic regret samples bad arms only logarithmically often and cannot identify quickly, and vice versa.

The laboratory samples two Gaussian arms with gap $0.5$ and $\sigma=1$ alternately and stops when the GLR statistic $n\hat\Delta^2/(4\sigma^2)$ exceeds $\log((1+\log 2n)/\delta)$, over 2,000 runs. The mean sample sizes are 117, 201 and 269 for $\delta=0.1$, $0.01$ and $0.001$, against lower bounds of 56, 144 and 221: the ratio falls from $2.08$ to $1.22$ as $\delta\to0$, as asymptotic optimality predicts. The observed error rates ($0.0045$, $0.0005$, $0$) are well below $\delta$, because the threshold is conservative.

```python
# Best-arm identification with fixed confidence: two Gaussian arms, uniform sampling and a GLR stopping rule,
# against the lower bound E[tau] >= T* kl(delta, 1 - delta) with T* = 8 sigma^2 / Delta^2.
import numpy as np
def t31_bai_checks():
    r = np.random.default_rng(3105); mu = np.array([0.5, 0.0]); sigma, M = 1.0, 2000
    Tstar = 8 * sigma ** 2 / (mu[0] - mu[1]) ** 2
    kl = lambda d: d * np.log(d / (1 - d)) + (1 - d) * np.log((1 - d) / d)
    out = []
    for delta in (0.1, 0.01, 0.001):
        taus, errs = [], 0
        for rep in range(M):
            s = np.zeros(2); n = 0
            while True:
                s += mu + sigma * r.normal(size=2); n += 1               # one sample of each arm per round
                diff = (s[0] - s[1]) / n
                Z = n * diff ** 2 / (4 * sigma ** 2)                     # generalized likelihood ratio statistic
                if Z > np.log((1 + np.log(2 * n)) / delta): break        # stopping threshold
            taus.append(2 * n); errs += diff < 0
        lb = Tstar * kl(delta)
        out.append((delta, np.mean(taus), lb, errs / M))
    return Tstar, out
t31_Tstar, t31_bai = t31_bai_checks()
for delta, tau, lb, err in t31_bai:
    print("delta %.3f: mean samples %.0f, lower bound T* kl(delta, 1-delta) = %.0f (ratio %.2f), error rate %.4f" % (delta, tau, lb, tau / lb, err))
```

### Linear bandits: the proof behind $d\sqrt T$

LinUCB's regret bound has two ingredients. The first is a confidence set that holds uniformly over time despite adaptively chosen actions. **Self-normalized bound (Abbasi-Yadkori, Pál and Szepesvári, 2011).** With $\sigma$-sub-Gaussian noise, $\Vert\theta\Vert\le S$, $V_t=\lambda I+\sum_{s\le t}x_sx_s^\top$ and the ridge estimate $\hat\theta_t$, with probability at least $1-\delta$, for all $t$,

```math
\Vert\hat\theta_t-\theta\Vert_{V_t}\le\beta_t=\sigma\sqrt{2\log(1/\delta)+\log\frac{\det V_t}{\det\lambda I}}+\sqrt\lambda S .
```

(The proof uses a martingale argument with the method of mixtures; it is cited, not derived.) The second ingredient is a deterministic inequality. **Elliptical potential lemma.** For any sequence of $\Vert x_t\Vert\le1$,

```math
\sum_{t=1}^T\min\big(1,\Vert x_t\Vert^2_{V_{t-1}^{-1}}\big)\le2\log\frac{\det V_T}{\det\lambda I}\le2d\log\Big(1+\frac T{d\lambda}\Big).
```

*Proof.* The matrix determinant lemma gives $\det V_t=\det V_{t-1}\big(1+\Vert x_t\Vert^2_{V_{t-1}^{-1}}\big)$, so $\log\det V_T-\log\det\lambda I=\sum_t\log(1+u_t)$ with $u_t=\Vert x_t\Vert^2_{V_{t-1}^{-1}}$, and $\min(1,u)\le2\log(1+u)$ for $u\ge0$. The second inequality is the AM–GM bound $\det V_T\le(\mathrm{tr}V_T/d)^d\le(\lambda+T/d)^d$. $\square$

*Regret.* On the confidence event, optimism gives an instantaneous regret $r_t\le2\beta_{t-1}\Vert x_t\Vert_{V_{t-1}^{-1}}$, and also $r_t\le2$ for bounded rewards, so $r_t\le2\beta_T\min(1,\Vert x_t\Vert_{V_{t-1}^{-1}})$ when $\beta_T\ge1$. Cauchy–Schwarz and the lemma then give

```math
\mathcal R_T\le\sqrt{T\sum_tr_t^2}\le2\beta_T\sqrt{2dT\log(1+T/(d\lambda))}=O\big(d\sqrt T\log T\big),
```

independent of the number of actions. Dani, Hayes and Kakade (2008) proved a matching $\Omega(d\sqrt T)$ lower bound for some action sets (cited). The bound's $\log\det V_T$ term is the *information gain* of the design, the same quantity that governs Gaussian-process bandits (GP-UCB, Chapter 55).

The laboratory runs LinUCB with this $\beta_t$ for 5,000 rounds in dimension 5 with 20 random unit actions per round. The determinant identity holds to $1.3\times10^{-14}$ at every step; the potential sum is $35.4$, below its bound $69.1$; and the regret is $2.2$ against the bound's $1908.6$. The bound is valid but loose by three orders of magnitude here, because it covers adversarially chosen action sets and the confidence width is conservative.

```python
# Linear bandits: the elliptical potential lemma and LinUCB's regret against its bound.
import numpy as np
def t31_linear_checks():
    r = np.random.default_rng(3106); d, K, T, lam, sig, delta = 5, 20, 5000, 1.0, 0.1, 0.05
    theta = r.normal(size=d); theta /= np.linalg.norm(theta); S = 1.0
    V = lam * np.eye(d); b = np.zeros(d); logdet0 = d * np.log(lam)
    pot = 0.0; reg = 0.0; maxdet_err = 0.0
    for t in range(T):
        X = r.normal(size=(K, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)    # unit-norm actions
        Vinv = np.linalg.inv(V); th = Vinv @ b
        beta = sig * np.sqrt(2 * np.log(1 / delta) + np.linalg.slogdet(V)[1] - logdet0) + np.sqrt(lam) * S
        width = np.sqrt(np.einsum('ij,jk,ik->i', X, Vinv, X))
        a = int(np.argmax(X @ th + beta * width)); x = X[a]
        u = x @ Vinv @ x; pot += min(1.0, u)
        ld_before = np.linalg.slogdet(V)[1]; V += np.outer(x, x)
        maxdet_err = max(maxdet_err, abs(np.linalg.slogdet(V)[1] - ld_before - np.log(1 + u)))    # matrix determinant lemma
        b += x * (x @ theta + sig * r.normal()); reg += (X @ theta).max() - x @ theta
    pot_bound = 2 * d * np.log(1 + T / (d * lam))
    reg_bound = 2 * beta * np.sqrt(T * pot_bound)
    return maxdet_err, pot, pot_bound, reg, reg_bound
t31_de, t31_pot, t31_potb, t31_reg, t31_regb = t31_linear_checks()
print("determinant identity error %.1e; elliptical potential sum %.1f <= 2 d log(1 + T/(d lambda)) = %.1f" % (t31_de, t31_pot, t31_potb))
print("LinUCB regret over 5,000 rounds %.1f <= bound 2 beta_T sqrt(T * potential bound) = %.1f" % (t31_reg, t31_regb))
assert t31_de < 1e-9 and t31_pot <= t31_potb and t31_reg <= t31_regb
```

### Contextual bandits by reduction to regression, and online convex optimization

For contextual bandits with a general class of policies or reward models, two families of algorithms exist. **EXP4** (Auer et al., 2002) runs exponential weights over $N$ policies with importance-weighted reward estimates and has regret $O(\sqrt{KT\log N})$, but it maintains a weight per policy, which is intractable for rich classes. **Oracle-efficient** methods call a supervised learner instead. The simplest, $\varepsilon$-greedy with an empirical-risk oracle and $\varepsilon_t\propto t^{-1/3}$, has regret of order $T^{2/3}$. **SquareCB** (Foster and Rakhlin, 2020) reaches the optimal $\sqrt T$ rate with an online regression oracle and *inverse gap weighting*: given predicted rewards $\hat y_a$ with best action $\hat b$, play

```math
p(a)=\frac1{K+\gamma(\hat y_{\hat b}-\hat y_a)}\quad(a\ne\hat b),\qquad p(\hat b)=1-\sum_{a\ne\hat b}p(a),
```

so an action is explored in inverse proportion to how much worse the model thinks it is. With $`\gamma\approx\sqrt{KT/\mathrm{Reg}_{\mathrm{sq}}(T)}`$ the regret is $`O(\sqrt{KT\cdot\mathrm{Reg}_{\mathrm{sq}}(T)})`$, where $`\mathrm{Reg}_{\mathrm{sq}}`$ is the oracle's online square-loss regret; the guarantee needs only realizability and holds for adversarial contexts (abstract read; the rate is stated from the paper). This reduction is how large recommendation systems can use any neural regressor as the model while keeping principled exploration.

**Online gradient descent, with proof.** For convex losses $f_t$ on a convex set of diameter $D$ with gradients bounded by $G$, the projected update $w_{t+1}=\Pi(w_t-\eta g_t)$ satisfies, for any comparator $u$, $\Vert w_{t+1}-u\Vert^2\le\Vert w_t-u\Vert^2-2\eta g_t^\top(w_t-u)+\eta^2G^2$, since projection does not increase distance. Summing, using convexity $f_t(w_t)-f_t(u)\le g_t^\top(w_t-u)$ and telescoping,

```math
\sum_t\big(f_t(w_t)-f_t(u)\big)\le\frac{D^2}{2\eta}+\frac{\eta G^2T}2=DG\sqrt T\quad\text{for }\eta=\frac D{G\sqrt T}.
```

$\square$ **Follow the regularized leader** with a strongly convex regularizer $R$ has regret at most $\frac{R(u)-\min R}{\eta}+\eta\sum_t\Vert g_t\Vert_\ast^2$ for linearized losses (the FTRL lemma, by a "be the leader" argument; Orabona's text gives it in this form); the entropic regularizer on the simplex gives Hedge, the Euclidean one online gradient descent, and data-adaptive ones AdaGrad. A bandit version with the Tsallis entropy of power $\frac12$, **Tsallis-INF** (Zimmert and Seldin, 2021), attains the optimal order of regret in both the stochastic and the adversarial regimes without knowing which one it faces, a "best of both worlds" guarantee (abstract read).

The laboratory compares inverse gap weighting with $\varepsilon$-greedy on a contextual bandit with 8 actions, logistic reward probabilities and a per-action linear ridge regression as the (misspecified) oracle. Over 20,000 rounds the mean regret of three runs is 907 with inverse gap weighting and 1,183 with $\varepsilon_t=(K/t)^{1/3}$. Online gradient descent on 5,000 quadratic losses in the unit ball has regret $60.5$ against the bound $DG\sqrt T=282.8$.

```python
# Contextual bandits by reduction to regression: inverse-gap weighting (SquareCB) against epsilon-greedy,
# and online gradient descent's regret bound.
import numpy as np
def t31_squarecb_checks():
    r = np.random.default_rng(3107); d, K, T = 6, 8, 20000
    W = r.normal(size=(K, d)) / np.sqrt(d)
    def run(rule, seed):
        rr = np.random.default_rng(seed); A = np.stack([np.eye(d)] * K); B = np.zeros((K, d)); reg = 0.0
        for t in range(1, T + 1):
            x = rr.normal(size=d); mean = 1 / (1 + np.exp(-W @ x))                 # reward probabilities
            yhat = np.array([np.linalg.solve(A[k], B[k]) @ x for k in range(K)])   # per-action ridge regression oracle
            best = int(np.argmax(yhat))
            if rule == "IGW":
                gam = np.sqrt(K * t)                                              # learning rate of order sqrt(K T)
                p = 1 / (K + gam * (yhat[best] - yhat)); p[best] = 0; p[best] = 1 - p.sum()
            else:
                eps = min(1.0, (K / t) ** (1 / 3)); p = np.full(K, eps / K); p[best] += 1 - eps
            a = rr.choice(K, p=p); y = float(rr.random() < mean[a])
            A[a] += np.outer(x, x); B[a] += y * x; reg += mean.max() - mean[a]
        return reg
    return {rule: np.mean([run(rule, s) for s in range(3)]) for rule in ("IGW", "eps-greedy t^(-1/3)")}
def t31_ogd_checks():
    r = np.random.default_rng(3108); T, d, Dn, G = 5000, 3, 2.0, 2.0          # ball of radius 1 (diameter 2), |grad| <= 2
    zs = r.normal(size=(T, d)); zs /= np.maximum(1, np.linalg.norm(zs, axis=1, keepdims=True))
    eta = Dn / (G * np.sqrt(T)); w = np.zeros(d); loss = 0.0
    for z in zs:                                                                 # losses f_t(w) = |w - z_t|^2
        loss += ((w - z) ** 2).sum(); w = w - eta * 2 * (w - z)
        nw = np.linalg.norm(w); w = w / max(1.0, nw)                             # projection onto the unit ball
    wstar = zs.mean(0); wstar /= max(1.0, np.linalg.norm(wstar)); best = ((zs - wstar) ** 2).sum()
    return loss - best, Dn * G * np.sqrt(T)
t31_cb = t31_squarecb_checks(); t31_ogd, t31_ogdb = t31_ogd_checks()
print("contextual bandit, 8 actions, 20,000 rounds, mean regret over 3 runs: " + ", ".join("%s %.0f" % kv for kv in t31_cb.items()))
print("online gradient descent regret %.1f <= D G sqrt(T) = %.1f" % (t31_ogd, t31_ogdb))
assert t31_ogd <= t31_ogdb
```

### Exploration in MDPs: lower bounds and optimistic algorithms

In an episodic MDP with $S$ states, $A$ actions, horizon $H$ and $T$ total steps, any algorithm has regret $\Omega(\sqrt{HSAT})$ on some instance (with $T$ counting steps; Azar, Osband and Munos, 2017, cite this established bound; its standard construction embeds a hard bandit problem at many state–stage pairs). Three families achieve near-matching upper bounds. **Optimism:** UCB-VI (Azar, Osband and Munos, 2017) runs value iteration on the empirical model with Bernstein-type bonuses derived from the empirical variance of the next-state values and achieves $\tilde O(\sqrt{HSAT}+H^2S^2A+H\sqrt T)$, which matches the lower bound when $T\ge H^3S^3A$ and $SA\ge H$; UCRL2 (Jaksch, Ortner and Auer, 2010) is the earlier average-reward version with regret of order $DS\sqrt{AT}$, $D$ being the diameter. Model-free Q-learning with UCB bonuses and the step size $(H+1)/(H+n)$ achieves $\tilde O(\sqrt{H^3SAT})$ (Jin et al., 2018), one factor $\sqrt H$ from optimal. **Posterior sampling:** PSRL (Osband, Russo and Van Roy, 2013) samples an MDP from the posterior at the start of each episode and follows its optimal policy, with expected regret $\tilde O(\tau S\sqrt{AT})$ for episode length $\tau$; it is the RL analogue of Thompson sampling and often explores better in practice. **Function approximation:** for linear MDPs, in which transitions and rewards are linear in known features of dimension $d$, optimistic least-squares value iteration (LSVI-UCB; Jin, Yang, Wang and Jordan, 2020) has polynomial runtime and regret polynomial in $d$ and $H$ and of order $\sqrt T$, independent of the number of states. Foster, Kakade, Qian and Rakhlin (2021) introduced the *decision-estimation coefficient*, which is both necessary and sufficient for sample-efficient interactive decision making and unifies bandits, RL and their structured variants under one complexity measure (all abstract read).

Two practical lessons follow. The bonuses that the proofs require are large: a constant chosen to make the confidence sets valid uniformly over all episodes keeps the agent exploring long after a smaller constant would have converged, so implementations scale the bonus down and lose the guarantee. And undirected exploration fails exactly where these algorithms succeed, on problems where the reward requires a long sequence of unlikely actions (the combination lock of Chapter 28 and RiverSwim below).

The laboratory uses RiverSwim (six states, swimming upstream to a large reward against a current that favours a small reward downstream) with horizon 20 and exact evaluation of each episode's policy. After 300, 1,000 and 3,000 episodes, $\varepsilon$-greedy Q-learning has cumulative regret 891.4, 2,971.4 and 8,914.1: linear, because it never reaches the upstream reward. Optimistic value iteration with the Hoeffding bonus of the theory is also linear over this horizon (903.3, 3,041.5, 9,159.6), because its bonus still dominates the rewards after 3,000 episodes. With the bonus scaled by 0.1 its regret is 217.4, 275.4 and 331.6: it finds the upstream reward early and its regret then grows slowly.

```python
# Exploration in an episodic MDP (RiverSwim): epsilon-greedy Q-learning against optimistic value iteration
# with count-based bonuses (UCB-VI style), regret measured exactly against the optimal policy.
import numpy as np
def t31_riverswim_checks():
    S, A, H, Kep = 6, 2, 20, 3000
    P = np.zeros((S, A, S)); R = np.zeros((S, A))
    for s in range(S):
        P[s, 0, max(s - 1, 0)] = 1.0                                       # "left": drift with the current
        if s == 0: P[s, 1, 0], P[s, 1, 1] = 0.6, 0.4
        elif s == S - 1: P[s, 1, s], P[s, 1, s - 1] = 0.6, 0.4
        else: P[s, 1, s + 1], P[s, 1, s], P[s, 1, s - 1] = 0.35, 0.6, 0.05
    R[0, 0] = 0.005; R[S - 1, 1] = 1.0
    def evaluate(pi):                                                      # pi[h, s, a] -> value from state 0
        V = np.zeros(S)
        for h in reversed(range(H)): V = (pi[h] * (R + P @ V)).sum(1)
        return V[0]
    V = np.zeros(S); opt = np.zeros((H, S, A))
    for h in reversed(range(H)):
        Q = R + P @ V; opt[h] = np.eye(A)[Q.argmax(1)]; V = Q.max(1)
    vstar = evaluate(opt); out = {}
    for method, scale in (("eps-greedy Q-learning", 0), ("optimistic VI, theory bonus", 1.0), ("optimistic VI, bonus x 0.1", 0.1)):
        r = np.random.default_rng(3109); regret = 0.0; curve = []
        Qt = np.zeros((H + 1, S, A)); n = np.zeros((S, A)); cnt = np.zeros((S, A, S)); rs = np.zeros((S, A))
        for k in range(Kep):
            if scale:
                Ph = np.where(n[..., None] > 0, cnt / np.maximum(n, 1)[..., None], 1.0 / S)
                Rh = np.where(n > 0, rs / np.maximum(n, 1), 0.0)
                bonus = scale * H * np.sqrt(np.log(S * A * H * Kep / 0.1) / (2 * np.maximum(n, 1)))
                V = np.zeros(S); pi = np.zeros((H, S, A))
                for h in reversed(range(H)):
                    Q = np.minimum(Rh + Ph @ V + bonus, H - h); pi[h] = np.eye(A)[Q.argmax(1)]; V = Q.max(1)
            else:
                pi = np.stack([0.05 + 0.9 * np.eye(A)[Qt[h].argmax(1)] for h in range(H)])  # epsilon = 0.1
            regret += vstar - evaluate(pi)
            s = 0
            for h in range(H):
                a = r.choice(A, p=pi[h, s]); s2 = r.choice(S, p=P[s, a])
                if scale: n[s, a] += 1; cnt[s, a, s2] += 1; rs[s, a] += R[s, a]
                else:
                    n[s, a] += 1; alpha = (H + 1) / (H + n[s, a])                # step size of Jin et al. (2018)
                    Qt[h, s, a] += alpha * (R[s, a] + Qt[h + 1, s2].max() - Qt[h, s, a])
                s = s2
            if k + 1 in (300, 1000, 3000): curve.append(regret)
        out[method] = curve
    return vstar, out
t31_vstar, t31_rs = t31_riverswim_checks()
print("RiverSwim, horizon 20, optimal value %.3f; cumulative regret after 300 / 1,000 / 3,000 episodes:" % t31_vstar)
for k, v in t31_rs.items(): print("  %-28s %s" % (k, " / ".join("%.1f" % x for x in v)))
```

### Bandits and language models, 2024–2025

Two questions connect this chapter to language models. *Can a language model explore when used as an agent?* Krishnamurthy et al. (2024) placed GPT-3.5, GPT-4 and Llama 2 in simple multi-armed bandits described entirely in the prompt and found that they did not robustly explore without substantial interventions: only GPT-4 with chain-of-thought and an externally summarized history, presented as sufficient statistics, behaved satisfactorily. *Does exploration help when collecting human feedback?* Dwaracherla et al. (2024) fitted a reward model to sequentially gathered feedback and found that an agent choosing queries by double Thompson sampling, with uncertainty from an epistemic neural network, reached high performance with far fewer queries; both the uncertainty estimate and the exploration scheme mattered. Exploratory preference optimization (XPO; Xie et al., 2024) adds an exploration bonus to online DPO in a one-line change and proves sample-efficiency guarantees for online RLHF. All three are from the papers' abstracts. The common message is that the principles of this chapter (posterior sampling, optimism, information value) carry over, but large models do not acquire them automatically from pretraining.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# Bernoulli bandit: regret of epsilon-greedy, UCB1, and Thompson sampling.
mus = np.array([0.5, 0.45, 0.4, 0.3, 0.2]); K = len(mus); T = 20000
def run(policy, seeds=20):
    regrets = []
    for sd in range(seeds):
        r = np.random.default_rng(sd); n = np.zeros(K); s = np.zeros(K); regret = 0.0
        for t in range(1, T + 1):
            a = policy(t, n, s, r)
            reward = r.random() < mus[a]; n[a] += 1; s[a] += reward; regret += mus.max() - mus[a]
        regrets.append(regret)
    return np.mean(regrets)
def eps_greedy(t, n, s, r, eps=0.05):
    if t <= K: return t - 1
    return r.integers(K) if r.random() < eps else int(np.argmax(s / n))
def ucb1(t, n, s, r):
    if t <= K: return t - 1
    return int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
def thompson(t, n, s, r):
    return int(np.argmax(r.beta(1 + s, 1 + n - s)))
gaps = mus.max() - mus
bound = sum(8 * np.log(T) / d + (1 + np.pi ** 2 / 3) * d for d in gaps if d > 0)
for name, pol in [("epsilon-greedy 0.05", eps_greedy), ("UCB1", ucb1), ("Thompson", thompson)]:
    print(f"{name:20s} mean regret over {T} rounds: {run(pol):7.1f}")
print(f"UCB1 regret bound: {bound:.0f};  linear regret of uniform play: {T * gaps.mean():.0f}")

# Lai-Robbins constant for these arms: sum over suboptimal arms of Delta / KL(mu_a || mu*).
kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
print("Lai-Robbins asymptotic regret ~", sum(d / kl(m, mus.max()) for m, d in zip(mus, gaps) if d > 0) * np.log(T))
# Reading the numbers: at this horizon UCB1's conservative bonus explores more than epsilon-greedy, but
# epsilon-greedy's regret keeps growing linearly in T while UCB1's grows like log T. The UCB1 bound is loose
# here, and the Lai-Robbins expression is an asymptotic rate, not a finite-time bound, so Thompson sampling
# can lie below it at moderate T.

# LinUCB with Sherman-Morrison updates on a linear contextual bandit.
d, n_actions = 8, 10; theta = rng.normal(size=d); theta /= np.linalg.norm(theta)
lam, beta = 1.0, 1.0
A_inv = np.eye(d) / lam; b = np.zeros(d); regret = 0.0
for t in range(3000):
    X = rng.normal(size=(n_actions, d)) / np.sqrt(d)            # one feature vector per action
    th = A_inv @ b
    ucb = X @ th + beta * np.sqrt(np.einsum("ij,jk,ik->i", X, A_inv, X))
    a = int(np.argmax(ucb)); x = X[a]
    r = x @ theta + 0.1 * rng.normal()
    Ax = A_inv @ x; A_inv -= np.outer(Ax, Ax) / (1 + x @ Ax); b += r * x   # Sherman-Morrison
    regret += (X @ theta).max() - x @ theta
print(f"LinUCB cumulative regret after 3000 rounds: {regret:.1f};  parameter error {np.linalg.norm(A_inv @ b - theta):.3f}")

# Hedge against adversarial losses: regret below sqrt(T/2 log N).
N, T2 = 50, 5000; eta = np.sqrt(8 * np.log(N) / T2)
L = np.zeros(N); learner = 0.0
for t in range(T2):
    p = np.exp(-eta * (L - L.min())); p /= p.sum()
    loss = rng.random(N) * 0.8; loss[7] *= 0.9               # expert 7 is slightly better
    learner += p @ loss; L += loss
print(f"Hedge regret {learner - L.min():.1f} <= bound {np.sqrt(T2 / 2 * np.log(N)):.1f}")

# EXP3 with importance-weighted loss estimates (bandit feedback).
gamma_e = np.sqrt(K * np.log(K) / ((np.e - 1) * T)); w = np.ones(K); reward_sum = 0.0
for t in range(T):
    p = (1 - gamma_e) * w / w.sum() + gamma_e / K
    a = rng.choice(K, p=p); r = float(rng.random() < mus[a]); reward_sum += r
    w[a] *= np.exp(gamma_e * (r / p[a]) / K); w /= w.max()
print(f"EXP3 regret on the stochastic instance: {T * mus.max() - reward_sum:.1f} (stochastic algorithms do better here)")
```

## Interview questions with model answers

**"Why does $\epsilon$-greedy with constant $\epsilon$ have linear regret?"** It keeps exploring uniformly forever, pulling each suboptimal arm about $\epsilon T/K$ times regardless of how clearly bad it is.

**"Explain UCB and its regret."** Play the arm with the highest optimistic estimate, mean plus a confidence bonus $\sqrt{2\log t/N_a}$; a suboptimal arm is pulled only until its bonus falls below about half its gap, about $8\log T/\Delta^2$ times, giving regret $O(\sum_a\log T/\Delta_a)$, which matches the Lai-Robbins lower bound up to constants.

**"How does Thompson sampling explore?"** It samples a plausible model from the posterior and acts optimally for it, so each arm is played with the posterior probability that it is best; uncertainty drives exploration, and it is asymptotically optimal for Bernoulli bandits.

**"Bandit or A/B test for a website headline?"** If the goal is to maximize clicks during a short campaign, a bandit; if the goal is a precise, unbiased estimate of the effect to inform a lasting decision, an A/B test, or a bandit with careful adaptive inference.

**"How do you evaluate a new recommendation policy from logs?"** Inverse propensity scoring with the logged propensities, preferably self-normalized or doubly robust, checking that the logging policy covers the new policy's actions.

**"What is the noisy TV problem?"** Curiosity bonuses based on prediction error reward irreducible randomness forever; bonuses should reward reducible uncertainty or novelty with a deterministic target, as in RND.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Bandit and online-learning questions appear in recommendation and advertising interviews and in quantitative-research interviews, where bet sizing and regret bounds are natural topics.

**Q1 (math). "Derive the UCB1 exploration bonus from Hoeffding's inequality."** For an arm with rewards in $[0,1]$ pulled $n$ times with empirical mean $\hat\mu$, Hoeffding gives $P(\mu>\hat\mu+c)\le e^{-2nc^2}$. Choosing the failure probability $t^{-4}$ at round $t$ gives $c=\sqrt{2\ln t/n}$, the UCB1 bonus (Auer, Cesa-Bianchi, and Fischer, 2002): the true mean exceeds $\hat\mu+\sqrt{2\ln t/n}$ with probability at most $t^{-4}$, small enough that the union over rounds and arms is summable. UCB1 plays the arm with the largest upper confidence bound, so an arm is played either because its mean is high (exploitation) or because it has been tried rarely and its bound is wide (exploration). The analysis shows that a suboptimal arm with gap $\Delta$ is played $O(\ln T/\Delta^2)$ times, giving regret $O(\sum_a\ln T/\Delta_a)$, logarithmic in $T$. The laboratory compares the two on four Bernoulli arms with gaps $0.05$ to $0.2$, and the result shows that asymptotic rates are not the whole story. At $T=20{,}000$, UCB1's regret ($328$) is actually larger than that of $\epsilon$-greedy with $\epsilon=0.1$ ($224$), because the UCB1 bonus is conservative for small gaps. But from $T=20{,}000$ to $200{,}000$, $\epsilon$-greedy's regret grows eightfold, to $1{,}793$, as constant exploration keeps paying a fixed cost per step, while UCB1's less than doubles, to $608$. Thompson sampling (Q3) has the lowest regret throughout: $66$ at $20{,}000$ and $98$ at $200{,}000$.

**Q2 (math). "What is the best possible regret for a stochastic bandit?"** Lai and Robbins (1985) proved that any algorithm that is consistent (sub-polynomial regret on every instance) must have, asymptotically, $\liminf_T R_T/\ln T\ge\sum_{a:\Delta_a>0}\Delta_a/\mathrm{KL}(\nu_a\Vert\nu^\ast)$, where $\mathrm{KL}(\nu_a\Vert\nu^\ast)$ is the divergence between the reward distribution of arm $a$ and that of the optimal arm. The intuition is that distinguishing arm $a$ from a hypothetical alternative in which it is optimal requires about $\ln T/\mathrm{KL}$ samples. For Bernoulli arms, KL-UCB and Thompson sampling achieve this constant. Independently of the instance, the minimax regret over all $K$-armed problems with rewards in $[0,1]$ is of order $\sqrt{KT}$, attained up to constants by MOSS; the hard instances have gaps of order $\sqrt{K/T}$, too small to detect reliably but large enough to cost regret.

**Q3 (stats). "Explain Thompson sampling for Bernoulli arms, and why it explores efficiently."** Give each arm a $\mathrm{Beta}(\alpha_a,\beta_a)$ prior, starting from $\mathrm{Beta}(1,1)$. At each round, sample $\theta_a$ from each posterior, play the arm with the largest sample, observe a success or failure, and update $\alpha_a\leftarrow\alpha_a+r$, $\beta_a\leftarrow\beta_a+1-r$ by conjugacy. The probability of playing an arm equals the posterior probability that it is the best ("probability matching"). Arms that are clearly inferior are rarely sampled high, and uncertain arms are sampled high often enough to be tried. Thompson sampling attains the Lai–Robbins bound for Bernoulli rewards (Agrawal and Goyal; Kaufmann et al., 2012), is simple to extend to contextual and structured problems with approximate posteriors, and handles delayed feedback well, since randomization prevents all simultaneous decisions from choosing the same arm. Its weaknesses are the need for a posterior, and poor behaviour when the prior is badly misspecified.

**Q4 (math). "What regret does explore-then-commit achieve, and why is it worse than UCB?"** Explore each of $K$ arms $m$ times, then commit to the empirically best. With two arms and gap $\Delta$, exploration costs $m\Delta$, and the probability of committing to the wrong arm is at most $e^{-m\Delta^2/4}$ by Hoeffding, costing up to $T\Delta$. If $\Delta$ is known, choosing $m\approx\frac{4}{\Delta^2}\ln\frac{T\Delta^2}{4}$ gives regret $O(\ln T/\Delta)$. If $\Delta$ is unknown, the best fixed $m$ is of order $T^{2/3}$, giving worst-case regret $O(T^{2/3})$, worse than the $O(\sqrt{T})$ minimax rate of adaptive algorithms. The lesson is that adaptivity (deciding when to stop exploring an arm based on what has been seen) is what achieves the optimal rates. A/B testing with a fixed horizon followed by deployment is explore-then-commit, which is why bandits are attractive when the cost of showing an inferior option during the test matters (the short questions above discuss when an A/B test is still preferable).

**Q5 (stats). "How do you evaluate a new recommendation policy from logs collected by an old one, and what must the logs contain?"** The inverse-propensity-score estimator of the new policy's value is $\hat V=\frac1n\sum_i\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i$, where $\mu$ is the logging policy's probability of the action actually shown. It is unbiased if $\mu(a\mid x)>0$ wherever $\pi(a\mid x)>0$, so the logs must record the propensity $\mu(a_i\mid x_i)$ at decision time; a deterministic logging policy makes evaluation of any different policy impossible, which is why production systems add some randomization. Large weights cause high variance (Chapter 30, Q4); clipping weights at a maximum reduces variance at the cost of bias, and self-normalized IPS, dividing by $\sum_iw_i$ instead of $n$, is biased but often much more accurate. Doubly robust estimators add a reward model. For slates and rankings, the number of possible actions is combinatorial, and estimators exploit structure, such as position-based click models, to keep weights manageable.

**Q6 (math). "State the regret of the Hedge algorithm and sketch the proof."** With $N$ experts and losses in $[0,1]$, Hedge keeps weights $w_i\propto\exp(-\eta L_i)$, where $L_i$ is expert $i$'s cumulative loss, and plays the weighted mixture. Its regret against the best expert after $T$ rounds is at most $\frac{\ln N}{\eta}+\frac{\eta T}{8}$, which with $\eta=\sqrt{8\ln N/T}$ is $\sqrt{T\ln N/2}$. The proof tracks the potential $\Phi_t=\ln\sum_iw_{i,t}$. It starts at $\ln N$ and ends at least at $-\eta L^\ast_T$, the contribution of the best expert, while each round decreases it by at least $\eta$ times the algorithm's expected loss minus $\eta^2/8$ (Hoeffding's lemma applied to the loss distribution under the weights). Rearranging gives the bound. The regret is sublinear in $T$ and only logarithmic in $N$, which is why one can compete with exponentially many experts. The same multiplicative-weights idea underlies boosting (AdaBoost is Hedge on examples), EXP3 for adversarial bandits (with regret $O(\sqrt{TK\ln K})$, using importance-weighted loss estimates for unobserved arms), and algorithms for zero-sum games.

**Q7 (stats). "You can repeatedly bet on a coin that lands heads with probability 0.6 at even odds. What fraction of your wealth should you bet each time?"** The Kelly criterion maximizes the expected logarithm of wealth, which maximizes the long-run growth rate almost surely. Betting fraction $f$, wealth is multiplied by $1+f$ with probability $p$ and by $1-f$ with probability $q=1-p$, so the growth rate is $g(f)=p\ln(1+f)+q\ln(1-f)$. Setting $g'(f)=p/(1+f)-q/(1-f)=0$ gives $f^\ast=p-q=0.2$, and $g(0.2)=0.6\ln1.2+0.4\ln0.8\approx0.0201$ per bet. With odds $b$ to one the formula is $f^\ast=p-q/b$. Overbetting is costly: at $f=0.4$, twice Kelly, the growth rate is $0.6\ln1.4+0.4\ln0.6\approx-0.0024$, slightly negative, so wealth shrinks almost surely despite a positive expected return per bet. Practitioners bet a fraction of Kelly ("half Kelly") because the edge $p$ is estimated with error and the growth curve is asymmetric: underbetting loses a little growth, overbetting loses a lot. The connection to online learning is that Kelly betting is the optimal strategy for universal portfolios and for compressing sequences, and log-wealth is the natural loss for sequential prediction.

**Q8 (depth). "Your bandit runs on a problem whose reward rates change over time. What breaks, and what do you use?"** Standard UCB and Thompson sampling assume stationary rewards; as counts grow, confidence intervals shrink and the algorithm stops exploring, so it fails to notice when a previously inferior arm becomes better. Remedies discount the past: sliding-window UCB uses only the last $W$ observations of each arm, discounted UCB weights observations by $\gamma^{t-s}$, and Thompson sampling with discounted or periodically reset posteriors behaves similarly. Change-point detection can trigger resets. The regret against a changing best arm is necessarily larger, of order $\sqrt{ST}$ up to logarithmic factors with $S$ changes. In practice, many apparently non-stationary effects in recommendation are contextual (time of day, user segment) and are better handled by contextual bandits with features, combined with a modest amount of forced exploration.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1 and Q3: regret of constant epsilon-greedy, UCB1, and Thompson sampling at several horizons.
means = np.array([0.5, 0.45, 0.4, 0.3]); T = 200_000; checkpoints = (2_000, 20_000, 200_000)
def run(policy, seed):
    r = np.random.default_rng(seed); n = np.zeros(4); s = np.zeros(4); regret = 0.0; out = []
    for t in range(1, T + 1):
        if policy == 'ucb':
            a = t - 1 if t <= 4 else int(np.argmax(s / n + np.sqrt(2 * np.log(t) / n)))
        elif policy == 'eps':
            a = r.integers(4) if (r.random() < 0.1 or t <= 4) else int(np.argmax(s / np.maximum(n, 1)))
        else:
            a = int(np.argmax(r.beta(1 + s, 1 + n - s)))
        x = r.random() < means[a]; n[a] += 1; s[a] += x; regret += means.max() - means[a]
        if t in checkpoints: out.append(regret)
    return out
for pol in ('eps', 'ucb', 'ts'):
    res = np.mean([run(pol, k) for k in range(3)], 0)
    print(f"Q1/Q3 {pol:3s}: mean regret at T = 2k, 20k, 200k: {np.round(res, 1).tolist()}")
T = 20_000

# Q2: Lai-Robbins constant for these arms (Bernoulli KL).
kl = lambda p, q: p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))
c = sum((means[0] - m) / kl(m, means[0]) for m in means[1:]); print(f"Q2 Lai-Robbins constant {c:.1f}, so regret >= about {c * np.log(T):.0f} at T={T} (asymptotically)")

# Q6: Hedge regret on random losses with N = 100 experts.
N, T6 = 100, 5000; losses = rng.random((T6, N)); losses[:, 7] *= 0.9   # expert 7 is slightly better
eta = np.sqrt(8 * np.log(N) / T6); L = np.zeros(N); alg = 0.0
for t in range(T6):
    w = np.exp(-eta * (L - L.min())); w /= w.sum(); alg += w @ losses[t]; L += losses[t]
print(f"Q6 Hedge regret {alg - L.min():.1f}, bound sqrt(T ln N / 2) = {np.sqrt(T6 * np.log(N) / 2):.1f}")

# Q5: IPS is unbiased with known propensities; self-normalized IPS has lower variance.
K = 5; n5 = 2000; mu = np.full(K, 1 / K); pi = np.array([0.6, 0.1, 0.1, 0.1, 0.1]); rew = np.array([0.8, 0.2, 0.3, 0.1, 0.5])
true_v = pi @ rew; ips, snips = [], []
for _ in range(2000):
    a = rng.integers(0, K, n5); r = rng.random(n5) < rew[a]; w = pi[a] / mu[a]
    ips.append(np.mean(w * r)); snips.append(np.sum(w * r) / np.sum(w))
print(f"Q5 true value {true_v:.3f}; IPS mean {np.mean(ips):.3f} sd {np.std(ips):.4f}; SNIPS mean {np.mean(snips):.3f} sd {np.std(snips):.4f}")

# Q7: Kelly growth rates.
g = lambda f, p=0.6: p * np.log(1 + f) + (1 - p) * np.log(1 - f)
print("Q7 growth at f=0.1, 0.2, 0.3, 0.4:", [round(g(f), 4) for f in (0.1, 0.2, 0.3, 0.4)])
wealth = np.ones(10000)
for _ in range(1000): wealth *= np.where(rng.random(10000) < 0.6, 1.4, 0.6)
print("Q7 median log-wealth per bet at twice Kelly, simulated:", round(np.median(np.log(wealth)) / 1000, 4), " mean wealth multiple (log10):", round(np.log10(wealth.mean()), 1))
```

**Q9 (math). "Why does KL-UCB beat UCB1, and when does the difference matter most?"** UCB1's bonus comes from Hoeffding's inequality, which by Pinsker replaces $\mathrm{kl}(\mu_a,\mu^\ast)$ with $2\Delta_a^2$; KL-UCB's index, the largest $q$ with $N_a\mathrm{kl}(\hat\mu_a,q)\le\log t$, keeps the true divergence, so a suboptimal arm is pulled about $\log T/\mathrm{kl}(\mu_a,\mu^\ast)$ times, the Lai–Robbins constant. The gap is largest for means near 0 or 1, such as click-through rates: in the laboratory, with means between 0.03 and 0.10, UCB1's regret is 444 and KL-UCB's 87. MOSS addresses a different gap, the worst case, removing the $\sqrt{\log T}$ from UCB1's $O(\sqrt{KT\log T})$.

**Q10 (math). "Sketch a regret bound for Thompson sampling."** In the Bayesian setting, define the information ratio $\Gamma_t=\Delta_t^2/I_t(A^\ast;(A_t,Y_t))$. If $\Gamma_t\le\Gamma$, then $\mathbb E\sum_t\Delta_t\le\sqrt{\Gamma T\sum_tI_t}\le\sqrt{\Gamma TH(A^\ast)}$ by Cauchy–Schwarz and the chain rule, since the total information gained about $A^\ast$ cannot exceed its entropy. Probability matching and Pinsker give $\Gamma\le K/2$, hence $\sqrt{\frac12KT\log K}$. The structure of the argument, "regret is paid only when information is gained", is what to remember; frequentist bounds (Agrawal and Goyal) show TS also attains Lai–Robbins for Bernoulli arms. In the laboratory the exact ratio never exceeds $0.492$ and the Bayesian regret is 16.9 against a bound of 63.4.

**Q11 (depth). "What is the Gittins index and why is it not used everywhere?"** For a discounted Bayesian bandit with independent arms, the optimal policy plays the arm with the largest index $\nu(x)=\sup_\tau\mathbb E[\sum_{t< \tau}\gamma^tr_t]/\mathbb E[\sum_{t< \tau}\gamma^t]$, computed per arm by calibration against a retirement reward; the joint posterior MDP never has to be solved. The index includes the value of information (a uniform-prior arm has index 0.6415 at $\gamma=0.8$, above its mean 0.5). It is not used everywhere because the theorem needs geometric discounting, an infinite horizon, independent arms that change only when played, and a correct prior; finite horizons, contexts, correlated or restless arms break it, and Thompson sampling or UCB give regret guarantees without these assumptions.

**Q12 (math). "Prove the elliptical potential lemma and use it to bound LinUCB's regret."** By the matrix determinant lemma, $\det V_t=\det V_{t-1}(1+\Vert x_t\Vert^2_{V_{t-1}^{-1}})$, so $\sum_t\log(1+u_t)=\log(\det V_T/\det\lambda I)\le d\log(1+T/(d\lambda))$, and $\min(1,u)\le2\log(1+u)$. On the confidence event, optimism gives $r_t\le2\beta_T\min(1,\Vert x_t\Vert_{V_{t-1}^{-1}})$, and Cauchy–Schwarz gives $\mathcal R_T\le2\beta_T\sqrt{2dT\log(1+T/(d\lambda))}=O(d\sqrt T\log T)$. The number of actions never appears; the price is the dimension and the validity of the self-normalized confidence set under adaptive sampling.

**Q13 (depth). "Your RL agent never finds a sparse reward. What does theory say, and what would you change?"** Undirected exploration can need time exponential in the length of the rewarding action sequence (combination lock, RiverSwim). Optimistic algorithms (UCB-VI, Q-learning with UCB bonuses) and posterior sampling (PSRL) have regret of order $\sqrt{HSAT}$ to $\sqrt{H^3SAT}$ in tabular problems, against a lower bound $\Omega(\sqrt{HSAT})$, and linear-MDP versions replace $S$ by the feature dimension. In practice the theoretical bonus constants are too large (in the laboratory the theory bonus still explores after 3,000 episodes, while a tenth of it reaches the upstream reward early), so one scales them, uses learned pseudo-counts or ensembles for uncertainty (Chapter 152), or adds demonstrations.

## Exercises

**Exercise 31.1.** Two arms have means 0.6 and 0.5. Using UCB1's bound, estimate how many times the worse arm is pulled in $10^6$ rounds.

*Solution.* $8\log(10^6)/0.1^2\approx8\cdot13.8/0.01\approx11{,}000$ (an upper bound; actual counts are usually smaller).

**Exercise 31.2.** Derive the LinUCB bonus as the maximum of $\theta^\top\phi$ over the ellipsoid $\Vert\theta-\hat\theta\Vert_A\le\beta$.

*Solution.* Write $\theta=\hat\theta+A^{-1/2}u$ with $\Vert u\Vert\le\beta$. Then $\theta^\top\phi=\hat\theta^\top\phi+u^\top A^{-1/2}\phi\le\hat\theta^\top\phi+\beta\Vert A^{-1/2}\phi\Vert=\hat\theta^\top\phi+\beta\sqrt{\phi^\top A^{-1}\phi}$.

**Exercise 31.3.** Show that the EXP3 loss estimate $\hat\ell(i)=\ell(i)\mathbf 1[a=i]/p(i)$ is unbiased.

*Solution.* $`\mathbb{E}_{a\sim p}[\hat\ell(i)]=p(i)\cdot\ell(i)/p(i)=\ell(i)`$.

**Exercise 31.4.** A logging policy recommends item A with probability 0.9 and B with 0.1. A new policy always recommends B. Using 1,000 logged events, about how many events inform the estimate, and what are the importance weights?

*Solution.* Only the roughly 100 events where B was shown contribute, each with weight $1/0.1=10$; the estimate's variance is about ten times that of a 1,000-sample on-policy estimate.

**Exercise 31.5.** Use Pinsker's inequality to show that for Bernoulli arms the KL-UCB index is never larger than the UCB index $\hat\mu+\sqrt{\log t/(2N)}$.

*Solution.* If $q$ satisfies $N\mathrm{kl}(\hat\mu,q)\le\log t$, then $2N(q-\hat\mu)^2\le N\mathrm{kl}(\hat\mu,q)\le\log t$, so $q\le\hat\mu+\sqrt{\log t/(2N)}$.

**Exercise 31.6.** Show that $\min(1,u)\le2\log(1+u)$ for $u\ge0$.

*Solution.* For $u\in[0,1]$, $\log(1+u)\ge u-u^2/2\ge u/2$. For $u>1$, $2\log(1+u)\ge2\log2>1$.

**Exercise 31.7.** For two Gaussian arms with variance $\sigma^2$ and gap $\Delta$, derive $T^\ast=8\sigma^2/\Delta^2$ for best-arm identification.

*Solution.* With proportions $(w,1-w)$, the closest alternative equalizes the means at the weighted average, and the divergence is $\frac{w(1-w)\Delta^2}{2\sigma^2}$, maximized at $w=\frac12$ with value $\Delta^2/(8\sigma^2)$; $T^\ast$ is its inverse.

**Exercise 31.8.** Derive the regret of online gradient descent with step $\eta$ and optimize $\eta$.

*Solution.* From $\Vert w_{t+1}-u\Vert^2\le\Vert w_t-u\Vert^2-2\eta g_t^\top(w_t-u)+\eta^2G^2$ and convexity, $\sum_t(f_t(w_t)-f_t(u))\le\frac{\Vert w_1-u\Vert^2}{2\eta}+\frac{\eta G^2T}2\le\frac{D^2}{2\eta}+\frac{\eta G^2T}2$, minimized at $\eta=D/(G\sqrt T)$ with value $DG\sqrt T$.

## Fundamentals and follow-up

### Exploration cost

**Fundamentals.** One arm yields 0.7 expected reward and a second yields 0.5. What expected reward is lost when the second arm is chosen once?

**Follow-up.** Over 100 choices a learning rule takes the lower-mean arm an expected 15 times. Compute expected pseudo-regret and explain when the calculation is valid.

### Worked solutions

**Fundamentals.** The expected gap is $0.7-0.5=0.2$. A single realized reward can differ from either expectation.

**Follow-up.** Pseudo-regret compares the expected reward of the best arm with the mean reward of the selected arm in each round. Only the lower-mean selections incur a gap of 0.2, giving $15\cdot0.2=3$. This uses fixed arm means and linearity of expectation, so the selection times can depend on previous rewards.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03); [Stanford CS234 (Winter 2026)](source:C06). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Lattimore and Szepesvári, *Bandit Algorithms* (Cambridge, 2020, freely available from the authors), is the definitive reference; Slivkins, "Introduction to multi-armed bandits" (2019), is a concise alternative. *Algorithms for Decision Making* ([B07](source:B07)) covers exploration and bandits; the MIT 6.S890 notes on learning in games ([B24](source:B24)) develop no-regret learning, multiplicative weights, and bandit feedback in games. Primary sources: Thompson (1933); Lai and Robbins (1985); Auer, Cesa-Bianchi, and Fischer, "Finite-time analysis of the multiarmed bandit problem" (2002); Auer et al., "The nonstochastic multiarmed bandit problem" (EXP3, 2002); Freund and Schapire (1997) for Hedge; Zinkevich (2003); Li et al., "A contextual-bandit approach to personalized news article recommendation" (LinUCB, 2010); Abbasi-Yadkori, Pál, and Szepesvári (2011); Agrawal and Goyal (2012); Russo et al., "A tutorial on Thompson sampling" (2018); Bellemare et al. (2016) for pseudo-counts; Burda et al. (2019) for RND; Osband et al., "Bootstrapped DQN" (2016). Theory sections: Garivier and Cappé, "The KL-UCB algorithm" (2011); Audibert and Bubeck (2009) for MOSS; Russo and Van Roy, "An information-theoretic analysis of Thompson sampling" (2016) and "Learning to optimize via information-directed sampling" (2018); Agrawal and Goyal (2017); Gittins (1979); Weber, "On the Gittins index for multiarmed bandits" (1992); Kaufmann, Cappé and Garivier (2016); Garivier and Kaufmann, "Optimal best arm identification with fixed confidence" (2016); Dani, Hayes and Kakade (2008); Foster and Rakhlin, "Beyond UCB" (2020); Orabona, *A Modern Introduction to Online Learning*; Zimmert and Seldin, "Tsallis-INF" (2021); Jaksch, Ortner and Auer (2010); Azar, Osband and Munos, "Minimax regret bounds for reinforcement learning" (2017); Jin, Allen-Zhu, Bubeck and Jordan, "Is Q-learning provably efficient?" (2018); Osband, Russo and Van Roy (2013) for PSRL; Jin, Yang, Wang and Jordan (2020) for LSVI-UCB; Foster, Kakade, Qian and Rakhlin, "The statistical complexity of interactive decision making" (2021); Krishnamurthy et al., "Can large language models explore in-context?" (2024); Dwaracherla et al., "Efficient exploration for LLMs" (2024); Xie et al., "Exploratory preference optimization" (2024).
