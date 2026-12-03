# Probabilistic graphical models, state-space models, and structured prediction

A joint distribution over many variables is intractable to store or query unless it has structure. Graphical models make the structure explicit: a graph whose nodes are random variables and whose missing edges encode conditional independences, so that the joint factorizes into small local pieces. This chapter develops directed models (Bayesian networks) and undirected models (Markov random fields and factor graphs), the d-separation criterion for reading independences from a graph, and exact inference by variable elimination and belief propagation, with complexity governed by treewidth. It then treats the sequence models that remain central in practice and in interviews: hidden Markov models, with the forward, backward, Viterbi, and Baum–Welch algorithms derived step by step; linear-Gaussian state-space models and the Kalman filter, derived as exact Bayesian inference; nonlinear filters (extended, unscented, and particle); and conditional random fields for structured prediction, including their gradient and their use on top of neural encoders. The later theory sections treat inference as optimisation (exponential families, mean field, the Bethe free energy and the convergence of loopy belief propagation), structure learning (Chow–Liu trees, Gaussian graphical models, continuous acyclicity constraints), exact MAP inference by graph cuts, the duration law, identifiability and spectral learning of HMMs, and structured prediction beyond the likelihood (label bias, margins, smoothed dynamic programming), ending with the research state to 2026. Every algorithm in the laboratories is checked against brute-force enumeration or exact Gaussian conditioning.

## Directed models

### Factorization

By the chain rule, any joint distribution factorizes as $p(x_1,\dots,x_n)=\prod_ip(x_i\mid x_1,\dots,x_{i-1})$. For binary variables, the last factor alone has $2^{n-1}$ parameters. A **Bayesian network** is a directed acyclic graph (DAG) $G$ together with conditional distributions such that

$$
p(x_1,\dots,x_n)=\prod_{i=1}^np\big(x_i\mid x_{\mathrm{pa}(i)}\big),
$$

where $\mathrm{pa}(i)$ are the parents of node $i$. If each node has at most $k$ binary parents, the model has at most $n2^k$ parameters instead of $2^n-1$. The factorization holds if and only if each variable is conditionally independent of its non-descendants given its parents (the local Markov property).

### d-separation

Which independences does the graph imply? Consider a path between two nodes and the three kinds of triples along it:

1. A **chain** $A\to B\to C$. Here $p(a,b,c)=p(a)p(b\mid a)p(c\mid b)$, so conditioning on $B$ makes $A$ and $C$ independent.
2. A **fork** $A\leftarrow B\to C$. The common cause $B$ makes $A$ and $C$ dependent, and conditioning on $B$ makes them independent.
3. A **collider** $A\to B\leftarrow C$. Here $p(a,b,c)=p(a)p(c)p(b\mid a,c)$, so $A$ and $C$ are marginally independent. Conditioning on $B$, or on any descendant of $B$, makes them dependent. This is "explaining away".

A path is **blocked** by a conditioning set $Z$ if it contains a chain or fork whose middle node is in $Z$, or a collider whose middle node is not in $Z$ and has no descendant in $Z$. $X$ and $Y$ are **d-separated** by $Z$ if every path between them is blocked. d-separation implies conditional independence in every distribution that factorizes according to the graph. Conversely, for almost all parameter values, d-connection implies dependence (faithfulness). The **Markov blanket** of a node, consisting of its parents, children, and children's other parents, renders it independent of all other nodes, which is what Gibbs sampling conditions on.

**A numerical collider.** Let $A$ and $C$ be independent fair bits and $B=A\oplus C$ (exclusive or). Then $A$ and $C$ are independent, but given $B=0$ we have $A=C$ with certainty, which is complete dependence. In a medical example, two independent diseases that both cause a symptom become negatively correlated among patients with the symptom: learning that one disease is present "explains away" the symptom and lowers the probability of the other. Selection on a collider produces spurious correlations in data, such as Berkson's paradox (Chapter 4).

**Bayesian networks are not causal models by default.** The same independences are encoded by different DAGs. $A\to B\to C$, $A\leftarrow B\leftarrow C$, and $A\leftarrow B\to C$ are **Markov equivalent**: all three say only that $A\perp C\mid B$. Two DAGs are Markov equivalent if and only if they have the same skeleton and the same v-structures (colliders whose parents are not adjacent). Observational data can therefore identify a DAG only up to its equivalence class. A causal interpretation, in which arrows mean interventions propagate along them, is an additional assumption (Chapter 4).

### Parameter learning

With complete data and discrete variables, the maximum-likelihood conditional probability tables are counts: $\hat p(x_i=k\mid\mathrm{pa}=j)=N_{ijk}/N_{ij}$, because the log-likelihood decomposes into one term per family. Dirichlet priors add pseudo-counts, which avoids zero probabilities. With latent variables or missing data, EM alternates inference of expected counts with these updates (Chapter 10). Structure learning (score-based search with BIC, or constraint-based tests as in the PC algorithm) recovers at most the Markov equivalence class and is statistically fragile with limited data.

## Undirected models and factor graphs

A **Markov random field** defines $p(x)=\frac1Z\prod_C\psi_C(x_C)$ over the cliques $C$ of an undirected graph, with nonnegative potentials $\psi_C$ and partition function $Z=\sum_x\prod_C\psi_C(x_C)$. Conditional independence is graph separation: $X_A\perp X_B\mid X_S$ if $S$ separates $A$ from $B$. The **Hammersley–Clifford theorem** states that a strictly positive distribution satisfies the separation independences of a graph if and only if it factorizes over the graph's cliques. Potentials are not probabilities and are not normalized locally, and computing $Z$ is generally #P-hard, which makes learning undirected models harder than learning directed ones. Writing $\psi_C=\exp(-E_C)$ gives an energy-based model, $p\propto e^{-E(x)}$, of which Ising models, Boltzmann machines, and conditional random fields are examples. A **factor graph** is a bipartite graph of variable nodes and factor nodes, $p(x)\propto\prod_af_a(x_{\partial a})$. It represents both directed and undirected models and makes the factorization explicit, which is convenient for message passing.

## Exact inference

### Variable elimination

To compute a marginal, sum out the other variables one at a time, pushing sums inside products. For $p(a,b,c,d)=p(a)p(b\mid a)p(c\mid a)p(d\mid b,c)$,

$$
p(d)=\sum_{b,c}p(d\mid b,c)\sum_ap(a)p(b\mid a)p(c\mid a)=\sum_{b,c}p(d\mid b,c)\thinspace \tau(b,c).
$$

Each elimination multiplies the factors containing the variable and sums it out, producing a new factor over the variable's neighbours. The cost is exponential in the size of the largest intermediate factor. The minimum over elimination orders of the largest factor size minus one is the graph's **treewidth**, so exact inference costs $O(nk^{w+1})$ for $k$ states and treewidth $w$. Trees have treewidth 1, chains of states are cheap, and grids of $n\times n$ binary variables have treewidth $n$, so they are intractable for large $n$. Finding the optimal order is NP-hard, and greedy heuristics (min-fill, min-degree) are used.

### Belief propagation

On a tree, all marginals can be computed with two passes of **sum-product** messages. With pairwise potentials $p(x)\propto\prod_i\phi_i(x_i)\prod_{(i,j)}\psi_{ij}(x_i,x_j)$, the message from $i$ to neighbour $j$ is

$$
m_{i\to j}(x_j)=\sum_{x_i}\phi_i(x_i)\psi_{ij}(x_i,x_j)\prod_{k\in N(i)\setminus j}m_{k\to i}(x_i),
$$

and the marginal is $p(x_i)\propto\phi_i(x_i)\prod_{k\in N(i)}m_{k\to i}(x_i)$. The message $m_{i\to j}$ is the result of eliminating the entire subtree on $i$'s side of the edge. Removing an edge of a tree separates it into two independent parts, which is why the messages are exact. Choosing a root, sending messages from the leaves inward and then outward, computes every marginal in time linear in the number of edges. Replacing sums by maxima (**max-product**, or max-sum in log space) computes the most probable configuration. Viterbi decoding is the chain case.

**Loopy belief propagation** applies the same updates on graphs with cycles, iterating until convergence. On a cycle, a node's evidence returns to it through the loop and is counted repeatedly, so the fixed points are generally not the true marginals. Loopy BP may not converge, and when it does, its fixed points are stationary points of the Bethe free energy. It works remarkably well for error-correcting codes (turbo and LDPC decoding) and is a basis for many approximate methods. The **junction tree algorithm** makes inference exact on any graph by clustering variables into a tree of cliques of size treewidth plus one and passing messages between clusters, at cost exponential in the treewidth. **Graph neural networks** (Chapter 49) can be viewed as learned, parameterized message passing.

### Approximate inference

When the treewidth is large, inference is approximated by sampling or by optimization. **MCMC** (Gibbs sampling, Metropolis–Hastings, and Hamiltonian Monte Carlo; Chapter 3) is asymptotically exact but may mix slowly. **Variational inference** chooses a tractable family $q$ and minimizes $\mathrm{KL}(q\Vert p)$, equivalently maximizing the evidence lower bound (Chapter 22). Mean-field VI uses a fully factorized $q(x)=\prod_iq_i(x_i)$, with coordinate updates $q_i(x_i)\propto\exp\mathbb{E}_{q_{-i}}[\log p(x)]$. Mean field is mode-seeking and underestimates uncertainty. Expectation propagation and loopy BP are related message-passing approximations.

## Hidden Markov models

An HMM has hidden states $z_t\in\lbrace 1,\dots,K\rbrace $ forming a Markov chain with initial distribution $\pi$ and transition matrix $A_{ij}=p(z_t=j\mid z_{t-1}=i)$, and observations emitted with $B_j(x)=p(x_t=x\mid z_t=j)$:

$$
p(x_{1:T},z_{1:T})=\pi_{z_1}B_{z_1}(x_1)\prod_{t=2}^TA_{z_{t-1}z_t}B_{z_t}(x_t).
$$

The graph is a chain of hidden states with one observation hanging from each, a tree, so every inference task has an efficient exact algorithm.

**Forward algorithm (filtering and likelihood).** Define $\alpha_t(j)=p(x_{1:t},z_t=j)$. Summing over the previous state and using the Markov properties,

$$
\alpha_t(j)=\sum_ip(x_{1:t-1},z_{t-1}=i)\thinspace p(z_t=j\mid z_{t-1}=i)\thinspace p(x_t\mid z_t=j)=B_j(x_t)\sum_i\alpha_{t-1}(i)A_{ij},
$$

with $\alpha_1(j)=\pi_jB_j(x_1)$. The likelihood is $p(x_{1:T})=\sum_j\alpha_T(j)$, computed in $O(TK^2)$ instead of the $O(K^T)$ of enumeration. The filtering distribution is $p(z_t\mid x_{1:t})\propto\alpha_t$.

**Backward algorithm and smoothing.** Define $\beta_t(i)=p(x_{t+1:T}\mid z_t=i)$. Then $\beta_T=1$ and $\beta_t(i)=\sum_jA_{ij}B_j(x_{t+1})\beta_{t+1}(j)$. The smoothed marginals combine both,

$$
\gamma_t(i)=p(z_t=i\mid x_{1:T})=\frac{\alpha_t(i)\beta_t(i)}{p(x_{1:T})},\qquad\xi_t(i,j)=p(z_t=i,z_{t+1}=j\mid x_{1:T})=\frac{\alpha_t(i)A_{ij}B_j(x_{t+1})\beta_{t+1}(j)}{p(x_{1:T})}.
$$

The first holds because the past and the future observations are conditionally independent given $z_t$.

**Numerical stability.** The products underflow for long sequences: $\alpha_t$ shrinks geometrically. Either normalize at each step, $\hat\alpha_t=\alpha_t/c_t$ with $c_t=\sum_j\alpha_t(j)$, so that $\log p(x_{1:T})=\sum_t\log c_t$ (scaling the backward pass by the same $c_t$), or work in log space with log-sum-exp.

**Viterbi decoding.** The most probable state sequence $\arg\max_zp(z\mid x)$ replaces the sum by a maximum: $\delta_t(j)=B_j(x_t)\max_i\delta_{t-1}(i)A_{ij}$ (in log space, sums of logarithms). Backpointers record the maximizing $i$ for each $j$ and $t$, and the path is traced back from $\arg\max_j\delta_T(j)$. The Viterbi path can differ from the sequence of individually most probable states $\arg\max_i\gamma_t(i)$, and that sequence may even contain impossible transitions (zero-probability links). Which one to report depends on whether the whole sequence or each position is scored.

**Baum–Welch (EM).** With unknown parameters, the E-step computes $\gamma$ and $\xi$ under the current parameters by forward–backward, and the M-step sets

$$
\pi_i=\gamma_1(i),\qquad A_{ij}=\frac{\sum_{t<T}\xi_t(i,j)}{\sum_{t<T}\gamma_t(i)},\qquad B_j(v)=\frac{\sum_t\gamma_t(j)\thinspace \mathbb{1}[x_t=v]}{\sum_t\gamma_t(j)},
$$

which are expected counts normalized, the maximizers of the expected complete-data log-likelihood. Like all EM algorithms, exact E-steps and improving M-steps give nondecreasing likelihood, but convergence to a global optimum or a finite local maximum is not guaranteed, so initialization matters (Chapter 10). The states are identifiable only up to permutation.

**Applications.** HMMs were the foundation of speech recognition (with Gaussian-mixture emissions, later neural hybrids; Chapter 52), part-of-speech tagging, gene finding, and regime-switching models in finance. Modern use includes alignment (CTC is a constrained HMM-like lattice) and interpretable sequence models.

## Linear-Gaussian state-space models and the Kalman filter

The continuous-state analogue of the HMM is the linear-Gaussian state-space model

$$
z_t=Fz_{t-1}+w_t,\quad w_t\sim\mathcal{N}(0,Q),\qquad x_t=Hz_t+v_t,\quad v_t\sim\mathcal{N}(0,R),
$$

with $z_1\sim\mathcal{N}(m_0,P_0)$ (control inputs $Bu_t$ can be added to the dynamics). Everything is jointly Gaussian, so the filtering distribution $p(z_t\mid x_{1:t})=\mathcal{N}(m_t,P_t)$ stays Gaussian and is computed exactly by two steps.

**Predict.** The previous posterior pushed through the linear dynamics gives $p(z_t\mid x_{1:t-1})=\mathcal{N}(m_t^-,P_t^-)$ with

$$
m_t^-=Fm_{t-1},\qquad P_t^-=FP_{t-1}F^\top+Q.
$$

**Update.** The predicted state and the observation are jointly Gaussian:

```math
\begin{bmatrix}z_t\\x_t\end{bmatrix}\sim\mathcal{N}\left(\begin{bmatrix}m^-_t\\Hm^-_t\end{bmatrix},\begin{bmatrix}P^-_t&P^-_tH^\top\\HP^-_t&HP^-_tH^\top+R\end{bmatrix}\right).
```

Gaussian conditioning (Chapter 3) gives

$$
S_t=HP_t^-H^\top+R,\qquad K_t=P_t^-H^\top S_t^{-1},\qquad m_t=m_t^-+K_t\big(x_t-Hm_t^-\big),\qquad P_t=(I-K_tH)P_t^-.
$$

The **innovation** $x_t-Hm_t^-$ is the surprise in the observation, with covariance $S_t$. The **Kalman gain** $K_t$ weighs it by the relative confidence in prediction against measurement. When $R\to0$, the filter trusts the measurement. When $P^-_t\to0$, it ignores it. The filter is not a heuristic. It is the exact posterior of this model, the minimum-mean-squared-error estimator, and the best linear estimator even when the noise is non-Gaussian but has the given covariances. The log-likelihood $\sum_t\log\mathcal{N}(x_t;Hm_t^-,S_t)$ comes out of the innovations for free, which is how parameters are fitted by maximum likelihood or EM.

**Numerical form.** The update $P=(I-KH)P^-$ can lose symmetry and positive definiteness in floating point. The **Joseph form** $P=(I-KH)P^-(I-KH)^\top+KRK^\top$ is valid for any gain and stays positive semidefinite. Square-root filters propagate Cholesky factors. The **Rauch–Tung–Striebel smoother** runs backward after filtering to compute $p(z_t\mid x_{1:T})$, with gain $G_t=P_tF^\top(P^-_{t+1})^{-1}$ and $m^s_t=m_t+G_t(m^s_{t+1}-m^-_{t+1})$, the Gaussian analogue of the backward pass.

**Nonlinear models.** For $z_t=f(z_{t-1})+w_t$ and $x_t=h(z_t)+v_t$, the **extended Kalman filter** linearizes $f$ and $h$ with their Jacobians at the current estimate. It fails when the nonlinearity is strong relative to the uncertainty. The **unscented Kalman filter** propagates $2n+1$ deterministically chosen sigma points through the nonlinearities and refits a Gaussian, capturing the mean and covariance to second order without Jacobians. **Particle filters** (sequential Monte Carlo) represent the posterior with weighted samples: propagate each particle through the dynamics, weight it by the likelihood $p(x_t\mid z_t)$, and resample when the effective sample size $(\sum w)^2/\sum w^2$ falls too low. They handle arbitrary nonlinearity and multimodality but need many particles in high dimension, because the weights degenerate (Chapter 3). These filters are the backbone of tracking, navigation, and sensor fusion in robotics and autonomous driving. Structured state-space neural layers (Chapter 19) reuse the same linear recurrence for a different purpose.

## Conditional random fields

A **linear-chain CRF** models a label sequence $y_{1:T}$ given an input $x$ directly, without modelling $x$:

$$
p(y\mid x)=\frac{1}{Z(x)}\exp\Big(\sum_{t=1}^T\big(U_{t,y_t}(x)+V_{y_{t-1},y_t}\big)\Big),\qquad Z(x)=\sum_{y'}\exp\Big(\sum_t\big(U_{t,y'_t}+V_{y'_{t-1},y'_t}\big)\Big),
$$

with unary (emission) scores $U_{t,k}(x)$ (from hand-crafted features, or from a neural encoder such as a BiLSTM or Transformer) and transition scores $V$. Compared with an HMM, the CRF is discriminative: its scores may depend on the whole input with arbitrary overlapping features, and it does not waste capacity modelling $p(x)$. Compared with independent per-token softmaxes, it models dependencies between labels, such as the rule in BIO tagging that I-PER cannot follow B-LOC.

**Inference.** $Z(x)$ is computed by the forward algorithm in log space, $\log\alpha_t(k)=U_{t,k}+\mathrm{logsumexp}_j\big(\log\alpha_{t-1}(j)+V_{jk}\big)$, in $O(TK^2)$. The best labelling is found by Viterbi.

**Learning.** The conditional log-likelihood $\ell=\mathrm{score}(x,y)-\log Z(x)$ is concave in the parameters for log-linear features. Its gradient is

$$
\nabla\ell=\phi(x,y)-\mathbb{E}_{y'\sim p(\cdot\mid x)}\big[\phi(x,y')\big],
$$

the observed features minus their expectation under the model, where the expectations of unary and transition features are the marginals $\gamma$ and $\xi$ from forward–backward. In a neural CRF, automatic differentiation through the log-space forward algorithm computes exactly these marginals, because the gradient of $\log Z$ with respect to a score is the marginal probability of that score's event. At the optimum, the model's expected feature counts match the empirical ones (moment matching). Structured perceptrons and structured SVMs replace the likelihood with Viterbi-based margin objectives. Semi-Markov CRFs label segments, and tree CRFs parse.

## Inference depth: normalization, smoothing, and learning

### Filtering, smoothing, and decoding answer different questions

Filtering computes $p(z_t\mid x_{1:t})$, smoothing computes $p(z_t\mid x_{1:T})$, and Viterbi decoding maximizes the probability of one entire path. A smoother can use future measurements, making it unsuitable as an online feature unless those measurements were available at the intended decision time. A Viterbi path need not maximize the number of correctly predicted positions; positionwise posterior modes minimize expected Hamming loss, while the MAP path minimizes whole-sequence zero–one loss. Constraints can make the sequence of positionwise modes an impossible path, so the decision loss and admissible output space both matter.

For a linear-Gaussian state-space model, let filtered moments be $(m_t,P_t)$ and next predicted moments $(m_{t+1}^-,P_{t+1}^-)$. Gaussian conditioning gives the backward smoother gain $J_t=P_tF^\top(P_{t+1}^-)^{-1}$ and updates

$$
\begin{aligned}
m_t^s&=m_t+J_t(m_{t+1}^s-m_{t+1}^-),\\
P_t^s&=P_t+J_t(P_{t+1}^s-P_{t+1}^-)J_t^\top.
\end{aligned}
$$

The future observation refines the next state, and its correction propagates back through the conditional dependence of the current state on the next. Use linear solves, not explicit inverses. A negative diagonal variance beyond roundoff is a numerical or modeling failure, not meaningful negative uncertainty. Joseph-form covariance updates and square-root filters help preserve symmetry and positive semidefiniteness in difficult numerical regimes.

### A CRF gradient is observed minus expected features

A linear-chain CRF defines $p_\theta(y\mid x)=\exp(\theta^\top F(x,y))/Z_\theta(x)$. For one labeled sequence,

$$
\nabla_\theta\log p_\theta(y\mid x)
=F(x,y)-\mathbb{E}_{p_\theta(Y\mid x)}[F(x,Y)].
$$

Differentiate $\log Z$: its derivative is the normalized sum of each candidate's feature vector. Forward–backward supplies the node and edge marginals needed for that expectation without enumerating every sequence. The Hessian of the negative log-likelihood is the covariance of $F$ under the model, so it is positive semidefinite for features linear in $\theta$. A neural encoder makes the total parameterization nonconvex even though the CRF layer retains this conditional structure.

Local normalization in a maximum-entropy Markov model normalizes outgoing transitions separately at each state. Global CRF normalization compares complete paths. This helps address label bias: a state with only one outgoing transition assigns it local probability one regardless of the evidence, while global path scoring can compare its total compatibility with alternatives. A CRF does not automatically cure a weak encoder, missing transitions, or annotation shift.

### Treewidth is about intermediate dependence

Conditional independences reduce storage only when inference preserves manageable factors. Eliminating a node connects its remaining neighbors in the induced graph; choosing a poor order can create a large factor even in a graph with a good order. Sparse original edges do not guarantee low treewidth. On a tree, a message summarizes an entire separated subtree; on a loop, feeding the same evidence back invalidates that simple independence argument. A converged loopy update can be a useful approximation, but convergence alone does not prove exact marginals.

Latent-state learning adds another distinction. EM's monotone observed-likelihood property assumes the E-step computes the required posterior quantities and the M-step improves the corresponding auxiliary objective. Approximate inference or early optimization can remove that guarantee. Even exact EM can approach a stationary point or a singular boundary; it is not guaranteed to find the best finite local maximum. Evaluate held-out likelihood, multiple initializations, and state interpretability separately.

### Laboratory: a structured exponential-family gradient

```python
def structured_depth_checks():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    paths = list(itertools.product((0, 1), repeat=3))
    features = np.array([[sum(y), sum(y[t] == y[t-1] for t in (1, 2))]
                         for y in paths], dtype=float)
    theta = np.array([0.3, -0.2])
    observed = features[3]
    def loglik(v):
        return v @ observed-logsumexp(features @ v)
    mass = np.exp(features @ theta-logsumexp(features @ theta))
    analytic = observed-mass @ features
    step = 1e-6
    finite = np.array([(loglik(theta+step*e)-loglik(theta-step*e))/(2*step)
                       for e in np.eye(2)])
    assert np.allclose(analytic, finite, atol=1e-8)
    centered = features-mass @ features
    covariance = centered.T @ (mass[:, None]*centered)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    print("structured depth: CRF feature expectation and PSD curvature passed")
structured_depth_checks()
```

## Exponential families and inference as optimisation

The sections above treat exact inference on trees and chains. Most models that matter in practice have cycles, and the approximate methods used on them (loopy belief propagation, mean field, their convergent relatives) are best understood through one idea: inference can be written as an optimisation problem over distributions, and each approximation corresponds to a particular way of simplifying that problem. This section develops that idea from the exponential-family form of a graphical model, following Wainwright and Jordan (2008) and Koller and Friedman (2009, chapter 11).

### Moments are derivatives of the log-partition function

A Markov random field with log-linear potentials is an **exponential family**: with a vector of sufficient statistics $\phi(x)$ (indicator functions of node and edge configurations, or products $x_ix_j$ for spins) and natural parameters $\theta$,

$$
p_\theta(x)=\exp\big(\theta^\top\phi(x)-A(\theta)\big),\qquad A(\theta)=\log\sum_x\exp\big(\theta^\top\phi(x)\big)=\log Z(\theta).
$$

Differentiating $A$ once and twice gives

$$
\nabla A(\theta)=\sum_x\frac{e^{\theta^\top\phi(x)}}{Z}\phi(x)=\mathbb E_\theta[\phi(X)],\qquad \nabla^2A(\theta)=\mathrm{Cov}_\theta[\phi(X)]\succeq0,
$$

so $A$ is convex, and its gradient maps parameters to **mean parameters** $\mu=\mathbb E_\theta[\phi]$, which for indicator statistics are exactly the node and edge marginals. Computing marginals and computing the gradient of $\log Z$ are therefore the same problem. Maximum likelihood with data $x^{(1)},\dots,x^{(N)}$ maximises $\theta^\top\bar\phi-A(\theta)$, where $\bar\phi$ is the empirical mean of $\phi$; its gradient is $\bar\phi-\mathbb E_\theta[\phi]$, and the optimum matches the model's moments to the data's (**moment matching**). The CRF gradient derived earlier in this chapter is the conditional special case. This explains why undirected models are harder to learn than directed ones: every gradient step needs the model's marginals, which on a graph with large treewidth must themselves be approximated. Two standard escapes avoid computing $Z$. **Pseudo-likelihood** (Besag, 1975) maximises $\sum_i\log p_\theta(x_i\mid x_{-i})$, in which each factor needs only a local normalisation over one variable, and it is consistent when the model is correct. **Contrastive divergence** estimates $\mathbb E_\theta[\phi]$ with a few Gibbs steps started at the data, a biased but cheap estimate.

### Inference as maximising entropy plus expected energy

For any distribution $q$ over configurations,

$$
\mathrm{KL}(q\Vert p_\theta)=\sum_xq(x)\log\frac{q(x)}{p_\theta(x)}=A(\theta)-\big(\theta^\top\mathbb E_q[\phi]+H(q)\big)\ge0,
$$

so $A(\theta)=\max_q\big\lbrace\theta^\top\mathbb E_q[\phi]+H(q)\big\rbrace$, with the maximum attained at $q=p_\theta$. Because the expected energy depends on $q$ only through its moments $\mu=\mathbb E_q[\phi]$, the maximisation can be taken over the set $\mathcal M$ of moment vectors realisable by some distribution, the **marginal polytope**, with $H$ replaced by the largest entropy of a distribution having those moments. This is the variational principle of Wainwright and Jordan. It is exact and useless as it stands: $\mathcal M$ is the convex hull of $\phi(x)$ over all configurations and needs exponentially many inequalities to describe, and the maximum-entropy function of $\mu$ has no closed form. Each approximate method replaces one or both.

**Mean field** restricts $q$ to fully factorised distributions $q(x)=\prod_iq_i(x_i)$. Every such $q$ is a real distribution, so the objective is a lower bound on $A(\theta)=\log Z$; the restricted set is not convex, so coordinate ascent finds a local optimum. For the Ising model $p(x)\propto\exp(\sum_ih_ix_i+\sum_{(i,j)}J_{ij}x_ix_j)$ with spins $x_i\in\lbrace-1,+1\rbrace$, parameterise $q_i$ by its mean $m_i\in(-1,1)$. Then $\mathbb E_q[\text{energy}]=\sum_ih_im_i+\sum_{(i,j)}J_{ij}m_im_j$ and $H(q)=\sum_iH_2\big((1+m_i)/2\big)$ with $H_2$ the binary entropy in nats, whose derivative with respect to $m_i$ is $-\mathrm{artanh}(m_i)$. Setting the derivative of the objective to zero gives the **mean-field equations**

$$
m_i=\tanh\Big(h_i+\sum_{j\in N(i)}J_{ij}m_j\Big),
$$

a self-consistent field in which each spin sees its neighbours only through their means. Mean field ignores correlations, so it is overconfident (the variance argument of Q4 below), and with strong couplings it settles in one mode.

**The Bethe approximation** keeps node and edge pseudomarginals $b_i$, $b_{ij}$ and makes two replacements. The marginal polytope is relaxed to the **local polytope** $\mathcal L$: nonnegative, normalised $b$ that are locally consistent, $\sum_{x_j}b_{ij}(x_i,x_j)=b_i(x_i)$. The entropy is replaced by the **Bethe entropy**

$$
H_{\mathrm B}(b)=\sum_iH(b_i)-\sum_{(i,j)}I(b_{ij})=\sum_{(i,j)}H(b_{ij})-\sum_i(d_i-1)H(b_i),
$$

with $d_i$ the degree of node $i$ and $I$ the mutual information of the edge pseudomarginal. On a tree both replacements are exact, because a tree distribution is determined by its node and edge marginals, $p(x)=\prod_ip_i(x_i)\prod_{(i,j)}p_{ij}(x_i,x_j)/(p_i(x_i)p_j(x_j))$, and its entropy then equals $H_{\mathrm B}$. Yedidia, Freeman and Weiss (2005) showed that on any graph the fixed points of loopy belief propagation are exactly the stationary points of the **Bethe free energy** $F_{\mathrm B}(b)=-\theta^\top b-H_{\mathrm B}(b)$ on $\mathcal L$. The argument is a Lagrangian computation: introduce multipliers $\lambda_{ji}(x_i)$ for the consistency constraints, set the derivatives with respect to $b_i$ and $b_{ij}$ to zero, and obtain $b_i\propto\phi_i\exp(\sum_{j}\lambda_{ji})$ and $b_{ij}\propto\psi_{ij}\phi_i\phi_j\exp(\sum_{k\ne j}\lambda_{ki}+\sum_{l\ne i}\lambda_{lj})$; writing $m_{j\to i}=\exp(\lambda_{ji})$ and imposing consistency turns these into the sum-product message update. Three consequences follow, and each is a frequent follow-up question. Because $\mathcal L\supsetneq\mathcal M$ on graphs with cycles, belief propagation can return pseudomarginals that no joint distribution has. Because $H_{\mathrm B}$ is not concave in general, the Bethe problem can have several stationary points, so loopy BP can have several fixed points or none it converges to. And $-F_{\mathrm B}$ at a fixed point estimates $\log Z$ but is not a bound in general; for attractive binary pairwise models Ruozzi (2012) proved that it is a lower bound (cited from knowledge). **Tree-reweighted** belief propagation (Wainwright, Jaakkola and Willsky, 2005) replaces $H_{\mathrm B}$ by a convex combination of tree entropies, which is concave and yields an upper bound on $\log Z$ and a unique optimum, at some cost in accuracy.

**Convergence.** Loopy BP is a fixed-point iteration $m\leftarrow F(m)$; it converges from any initialisation, to a unique fixed point, if $F$ is a contraction. Mooij and Kappen (2005) gave a sufficient condition for binary pairwise models: the spectral radius of the matrix indexed by directed edges, with entry $\tanh\vert J_{ik}\vert$ from edge $k\to i$ to edge $i\to j$ for $k\in N(i)\setminus j$, must be below one. The condition says that evidence circulating around loops is attenuated faster than it is reinforced, which is the quantitative form of the "double counting" intuition. It is sufficient, not necessary. When updates oscillate, **damping**, $m\leftarrow(1-\lambda)F(m)+\lambda m$ with $\lambda\in(0,1)$, has the same fixed points and often converges where the undamped iteration does not.

### Laboratory: exact, Bethe and mean-field inference on a frustrated grid

The laboratory builds an Ising model on a $3\times3$ grid with random fields and couplings of random sign (a frustrated model), computes exact marginals and $\log Z$ by enumerating the 512 configurations, and compares loopy BP, damped BP ($\lambda=0.5$) and mean field as the coupling strength $\vert J\vert$ grows. At $\vert J\vert=0.1$, BP converged in 11 iterations with a maximum marginal error of $10^{-4}$ and a Bethe estimate of $\log Z$ equal to the exact 6.5461 to four decimals, while mean field erred by 0.0047 in the marginals and its bound was 6.4921. At $\vert J\vert=0.3$ and 0.6, BP converged in 22 and 62 iterations with errors 0.0029 and 0.0176, and the Bethe estimates (6.9631, 8.4085) stayed within 0.004 of the exact values (6.9648, 8.4121); mean field's errors grew to 0.081 and 0.378, the second a qualitatively wrong answer, and its bounds (6.4873, 7.4078) fell well below. At $\vert J\vert=1.0$, undamped BP did not converge in 500 iterations and its beliefs were off by 0.351; damping made it converge in 610 iterations to beliefs off by 0.046, with a Bethe estimate of 11.2357 against the exact 11.4116. The Mooij–Kappen spectral radius was 0.173, 0.505, 0.93 and 1.319 at the four strengths: below one exactly where plain BP converged, as the sufficient condition predicts, and above one where it failed. Finite differences of the exact $\log Z$ with respect to the fields reproduced the exact spin means to $5\times10^{-9}$, the identity $\nabla A=\mathbb E[\phi]$.

```python
def chapter48_variational_lab():
    import itertools
    import numpy as np
    rng = np.random.default_rng(4801)
    n = 9
    edges = [(r * 3 + c, r * 3 + c + 1) for r in range(3) for c in range(2)] + \
            [(r * 3 + c, (r + 1) * 3 + c) for r in range(2) for c in range(3)]
    h = rng.normal(0, 0.3, n)
    sign = rng.choice([-1.0, 1.0], len(edges))
    states = np.array(list(itertools.product([-1, 1], repeat=n)), dtype=float)

    def exact(J, h=h):
        energy = states @ h + sum(J[k] * states[:, i] * states[:, j] for k, (i, j) in enumerate(edges))
        logz = np.logaddexp.reduce(energy)
        return np.exp(energy - logz) @ (states > 0), logz

    def loopy(J, damping=0.0, iters=500, tol=1e-10):
        vals = np.array([-1.0, 1.0]); nbr = {i: [] for i in range(n)}; pot = {}
        for k, (i, j) in enumerate(edges):
            nbr[i].append(j); nbr[j].append(i)
            pot[(i, j)] = np.exp(J[k] * np.outer(vals, vals)); pot[(j, i)] = pot[(i, j)].T
        phi = np.exp(np.outer(h, vals))
        m = {key: np.full(2, 0.5) for key in pot}
        for it in range(iters):
            new = {}
            for (i, j) in pot:
                prod = phi[i].copy()
                for k in nbr[i]:
                    if k != j: prod = prod * m[(k, i)]
                msg = prod @ pot[(i, j)]; msg = msg / msg.sum()
                new[(i, j)] = (1 - damping) * msg + damping * m[(i, j)]
            delta = max(np.abs(new[key] - m[key]).max() for key in m); m = new
            if delta < tol: break
        b = np.array([phi[i] * np.prod([m[(k, i)] for k in nbr[i]], axis=0) for i in range(n)])
        b = b / b.sum(1, keepdims=True)
        bethe = 0.0                                                   # -F_Bethe from node and edge beliefs
        for (i, j) in edges:
            ci = phi[i] * np.prod([m[(k, i)] for k in nbr[i] if k != j], axis=0)
            cj = phi[j] * np.prod([m[(k, j)] for k in nbr[j] if k != i], axis=0)
            bij = pot[(i, j)] * np.outer(ci, cj); bij = bij / bij.sum()
            bethe += np.sum(bij * np.log(pot[(i, j)] * np.outer(phi[i], phi[j]))) - np.sum(bij * np.log(bij))
        for i in range(n):
            bethe += (len(nbr[i]) - 1) * (np.sum(b[i] * np.log(b[i])) - np.sum(b[i] * np.log(phi[i])))
        return b[:, 1], it + 1, delta < tol, bethe

    def meanfield(J, iters=500):
        W = np.zeros((n, n))
        for k, (i, j) in enumerate(edges): W[i, j] = W[j, i] = J[k]
        mu = np.zeros(n)
        for _ in range(iters):
            for i in range(n): mu[i] = np.tanh(h[i] + W[i] @ mu)
        q = (1 + mu) / 2
        entropy = -np.sum(q * np.log(q) + (1 - q) * np.log(1 - q))
        return q, h @ mu + 0.5 * mu @ W @ mu + entropy                 # lower bound on log Z

    def mooij_kappen(J):
        directed = list(edges) + [(j, i) for i, j in edges]
        w = {}
        for k, (i, j) in enumerate(edges): w[(i, j)] = w[(j, i)] = abs(J[k])
        pos = {e: a for a, e in enumerate(directed)}; A = np.zeros((len(directed), len(directed)))
        for (i, j) in directed:
            for (k, i2) in directed:
                if i2 == i and k != j: A[pos[(i, j)], pos[(k, i)]] = np.tanh(w[(k, i)])
        return np.abs(np.linalg.eigvals(A)).max()

    for scale in (0.1, 0.3, 0.6, 1.0):
        J = scale * sign
        ex, logz = exact(J)
        bp, it, conv, bethe = loopy(J)
        bpd, itd, convd, _ = loopy(J, damping=0.5, iters=5000)
        mf, bound = meanfield(J)
        print(f"|J|={scale:.1f}: BP error {np.abs(bp - ex).max():.4f} ({'converged' if conv else 'not converged'} in {it}), "
              f"damped BP {np.abs(bpd - ex).max():.4f} ({'converged' if convd else 'not converged'} in {itd}), "
              f"mean field {np.abs(mf - ex).max():.4f}; log Z {logz:.4f}, Bethe {bethe:.4f}, mean-field bound {bound:.4f}; "
              f"Mooij-Kappen radius {mooij_kappen(J):.3f}")
    J = 0.6 * sign; ex, _ = exact(J); eps = 1e-6
    grad = [(exact(J, h + eps * e)[1] - exact(J, h - eps * e)[1]) / (2 * eps) for e in np.eye(n)]
    print(f"d log Z / d h_i versus E[x_i]: max difference {np.abs(np.array(grad) - (2 * ex - 1)).max():.1e}")
chapter48_variational_lab()
```

## Learning the structure of a graphical model

Structure learning asks which edges a model should have. It is asked in interviews both for its own sake and because its failure modes (non-identifiability, multiple testing, fragile orientation) recur in causal discovery (Chapter 4).

**Score-based learning and Chow–Liu trees.** With complete discrete data and maximum-likelihood parameters, the log-likelihood of a DAG decomposes over families. Substituting the counted conditional probabilities gives

$$
\ell(G)=N\sum_i\Big(\hat I\big(X_i;X_{\mathrm{pa}(i)}\big)-\hat H(X_i)\Big),
$$

where $\hat I$ and $\hat H$ are the empirical mutual information and entropy: the entropy terms do not depend on $G$, and each family contributes the information its parents carry about the child. Adding a parent never decreases $\hat I$, so the likelihood always prefers denser graphs, and a penalty such as BIC's $\tfrac12\log N$ per free parameter is needed. Search over DAGs is NP-hard in general (Chickering, 1996, cited from knowledge). **Trees** are the exception. If each node has at most one parent, the score is $N\sum_{(i,j)\in\text{tree}}\hat I(X_i;X_j)$ plus a constant, which is maximised by a **maximum-weight spanning tree** with edge weights $\hat I(X_i;X_j)$ (Chow and Liu, 1968). Computing all pairwise informations costs $O(Nd^2)$ and Kruskal's algorithm $O(d^2\log d)$. The direction of the edges does not matter, since trees with the same skeleton have no v-structures and are Markov equivalent. Equivalently, the Chow–Liu tree is the tree distribution closest to the empirical distribution in $\mathrm{KL}(\hat p\Vert q)$. Recovery of the true tree requires each true edge's information to exceed the sampling noise of the competing pairs, so weak edges are found late or never.

**Constraint-based learning.** The PC algorithm starts from the complete graph, removes an edge when a conditional-independence test accepts independence given some subset of the current neighbours (growing the subset size), and then orients v-structures and propagates orientations. It is correct under faithfulness with perfect tests; with finite data, one wrong test early on removes an edge for good and changes later tests, and its output is an equivalence class, not a DAG.

**Continuous structure learning.** NOTEARS (Zheng et al., 2018) replaces the combinatorial acyclicity constraint for a weighted adjacency matrix $W$ by a smooth equation,

$$
h(W)=\mathrm{tr}\big(e^{W\circ W}\big)-d=\sum_{k\ge1}\frac{\mathrm{tr}\big((W\circ W)^k\big)}{k!}=0,
$$

where $\circ$ is the elementwise product. The entries of $(W\circ W)^k$ on the diagonal sum the weights of closed walks of length $k$; they are nonnegative, so $h(W)=0$ exactly when there is no cycle. A least-squares fit of a linear structural equation model under this constraint is solved by an augmented Lagrangian. The method made structure learning a differentiable optimisation, but its benchmark successes have a caveat: Reisach, Seiler and Weichwald (2021) showed that in commonly simulated additive-noise data the marginal variance tends to increase along the causal order ("varsortability"), that a baseline sorting by variance matches the continuous methods on such data, and that on standardised data those methods fail to identify the true graph or its equivalence class.

### Gaussian graphical models

For $x\sim\mathcal N(\mu,\Sigma)$ with precision matrix $\Theta=\Sigma^{-1}$,

$$
x_i\perp x_j\mid x_{-ij}\iff\Theta_{ij}=0.
$$

*Proof.* The density is proportional to $\exp(-\tfrac12(x-\mu)^\top\Theta(x-\mu))$, whose quadratic form contains the term $x_ix_j$ only through $\Theta_{ij}$. The conditional distribution of $(x_i,x_j)$ given the rest is Gaussian with precision equal to the $2\times2$ block $\Theta_{\lbrace ij\rbrace}$ of the joint precision (the Schur-complement identity of Chapter 1), so its conditional covariance is $\Theta_{\lbrace ij\rbrace}^{-1}$, whose off-diagonal entry is $-\Theta_{ij}/(\Theta_{ii}\Theta_{jj}-\Theta_{ij}^2)$. This vanishes exactly when $\Theta_{ij}=0$. The **partial correlation** of $x_i$ and $x_j$ given the rest is therefore $-\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}$. $\square$

The graph of a Gaussian is thus read off the zero pattern of the precision, while the covariance of a chain is typically dense: marginal correlation measures all paths, partial correlation only the direct edge. Estimating $\Theta$ by inverting the sample covariance gives a dense matrix (and fails when $n\le d$). The **graphical lasso** (Friedman, Hastie and Tibshirani, 2008) maximises the penalised Gaussian log-likelihood $\log\det\Theta-\mathrm{tr}(S\Theta)-\alpha\sum_{i\ne j}\vert\Theta_{ij}\vert$, a convex problem whose solution is sparse; neighbourhood selection (lasso regression of each variable on the others) estimates the same support. The penalty biases the nonzero entries toward zero, so the support and the values are usually re-estimated separately.

### Laboratory: Chow–Liu, partial correlations and acyclicity

The laboratory samples a random tree over eight binary variables and runs Chow–Liu at three sample sizes; checks the precision-matrix theorem on a ten-variable Gaussian chain; compares the inverse sample covariance with the graphical lasso; and evaluates the NOTEARS function. Chow–Liu recovered 3, 5 and 6 of the 7 true edges with 100, 1,000 and 10,000 samples. In every case the learned tree's training log-likelihood was at least that of the true tree ($-461.7$ against $-467.8$ at $n=100$), as the optimality argument guarantees: the misses are not failures of the algorithm but of the data. The population mutual informations of the true edges, estimated from 200,000 samples, ranged from 0.0000 to 0.0768 nats; the edge whose two conditional probabilities happen to be nearly equal carries no detectable information and cannot be recovered at any practical sample size. For the Gaussian chain, the smallest covariance entry was 0.0009 in absolute value (dense), while the precision had 72 exact zeros; the partial correlation of neighbours 0 and 1, computed by conditioning the covariance, was 0.4000, equal to $-\Theta_{01}/\sqrt{\Theta_{00}\Theta_{11}}$, and that of non-neighbours 0 and 2 was zero. With 400 samples, thresholding the inverse sample covariance at $10^{-3}$ found all 9 chain edges but also declared all 36 non-edges to be edges, while the graphical lasso with $\alpha=0.05$ found the 9 edges with 6 spurious ones. $h(W)$ was exactly zero for a random upper-triangular (acyclic) weight matrix and 0.0308 after one back edge was added.

```python
def chapter48_structure_lab():
    import numpy as np
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.linalg import expm
    from sklearn.covariance import GraphicalLasso
    rng = np.random.default_rng(4802)
    d = 8
    parent = [-1] + [int(rng.integers(0, i)) for i in range(1, d)]
    true_tree = {tuple(sorted((i, parent[i]))) for i in range(1, d)}
    cpt = rng.uniform(0.1, 0.9, (d, 2))                                 # P(x_i = 1 | parent value)
    def sample(n):
        x = np.zeros((n, d), dtype=int); x[:, 0] = rng.random(n) < 0.5
        for i in range(1, d): x[:, i] = rng.random(n) < cpt[i, x[:, parent[i]]]
        return x
    def mutual_information(x):
        n, dd = x.shape; mi = np.zeros((dd, dd))
        for i in range(dd):
            for j in range(i + 1, dd):
                joint = np.histogram2d(x[:, i], x[:, j], bins=2)[0] / n
                outer = np.outer(joint.sum(1), joint.sum(0)); nz = joint > 0
                mi[i, j] = mi[j, i] = np.sum(joint[nz] * np.log(joint[nz] / outer[nz]))
        return mi
    def tree_loglik(x, edges):                                           # N (sum of edge MI - sum of entropies)
        mi = mutual_information(x); p1 = x.mean(0)
        return len(x) * (sum(mi[a, b] for a, b in edges) + np.sum(p1 * np.log(p1) + (1 - p1) * np.log(1 - p1)))
    for n in (100, 1000, 10000):
        xs = sample(n); tree = minimum_spanning_tree(-mutual_information(xs)).tocoo()
        found = {tuple(sorted((int(a), int(b)))) for a, b in zip(tree.row, tree.col)}
        print(f"Chow-Liu, n={n:5d}: {len(found & true_tree)} of {d - 1} true edges; training log-likelihood "
              f"{tree_loglik(xs, found):.1f} (learned) vs {tree_loglik(xs, true_tree):.1f} (true tree)")
    mi_pop = mutual_information(sample(200000))
    print("mutual information of the true edges:", sorted(round(mi_pop[a, b], 4) for a, b in true_tree))

    g = np.random.default_rng(4803); dg = 10
    theta = 2.0 * np.eye(dg)
    for i in range(dg - 1): theta[i, i + 1] = theta[i + 1, i] = -0.8
    sigma = np.linalg.inv(theta)
    print(f"Gaussian chain: smallest |Sigma_ij| {np.abs(sigma).min():.4f}; exact zeros in Theta {(theta == 0).sum()}")
    def conditional_cov(a, b, given):
        return sigma[a, b] - sigma[a, given] @ np.linalg.solve(sigma[np.ix_(given, given)], sigma[given, b])
    for a, b in ((0, 1), (0, 2)):
        rest = [k for k in range(dg) if k not in (a, b)]
        pc = conditional_cov(a, b, rest) / np.sqrt(conditional_cov(a, a, rest) * conditional_cov(b, b, rest))
        pp = -theta[a, b] / np.sqrt(theta[a, a] * theta[b, b])
        print(f"partial correlation ({a},{b}): by conditioning {abs(pc) if abs(pc) < 1e-12 else pc:.4f}, "
              f"from the precision {abs(pp) if abs(pp) < 1e-12 else pp:.4f}")
    x = g.multivariate_normal(np.zeros(dg), sigma, 400)
    edges = np.abs(np.triu(theta, 1)) > 0; upper = np.triu(np.ones((dg, dg), bool), 1)
    for name, P in (("inverse sample covariance", np.linalg.inv(np.cov(x.T))),
                    ("graphical lasso, alpha=0.05", GraphicalLasso(alpha=0.05).fit(x).precision_)):
        est = (np.abs(P) > 1e-3) & upper
        print(f"{name}: {(est & edges).sum()} of {edges.sum()} chain edges, {(est & ~edges).sum()} spurious "
              f"among {(upper & ~edges).sum()} non-edges")
    r = np.random.default_rng(4804)
    W = np.triu(r.normal(size=(5, 5)), 1) * (r.random((5, 5)) < 0.6)
    h = lambda W: np.trace(expm(W * W)) - W.shape[0]
    Wc = W.copy(); Wc[4, 0] = 0.5
    print(f"NOTEARS h(acyclic W) = {h(W):.2e}; h(W with a back edge) = {h(Wc):.4f}")
chapter48_structure_lab()
```

## MAP inference: linear programs and graph cuts

The most probable configuration maximises $\theta^\top\phi(x)$, a linear function of $\phi(x)$, so MAP inference is a linear program over the marginal polytope $\mathcal M$, whose vertices are the configurations. Relaxing $\mathcal M$ to the local polytope $\mathcal L$ gives the standard **LP relaxation**: exact on trees, and in general an upper bound on the MAP score whose solution may be fractional. Max-product belief propagation and dual-decomposition methods can be read as algorithms for this LP or its dual (Sontag, Globerson and Jaakkola, 2011, cited from knowledge), and a certificate of optimality comes from closing the gap between a primal labelling and a dual bound.

One important class is solved exactly in polynomial time even though its marginals are #P-hard: binary pairwise energies

$$
E(x)=\sum_i\theta_i(x_i)+\sum_{(i,j)}E_{ij}(x_i,x_j),\qquad x_i\in\lbrace0,1\rbrace,
$$

that are **submodular**, meaning $E_{ij}(0,1)+E_{ij}(1,0)\ge E_{ij}(0,0)+E_{ij}(1,1)$ for every edge. Write $E_{ij}(0,0)=A$, $(0,1)=B$, $(1,0)=C$, $(1,1)=D$. Checking the four cases shows

$$
E_{ij}(x_i,x_j)=A+(C-A)x_i+(D-C)x_j+(B+C-A-D)(1-x_i)x_j.
$$

The linear terms are absorbed into the unaries, and the last term is nonnegative exactly under submodularity. Now build a graph with a source $s$, a sink $t$ and one node per variable; a cut $(S,T)$ with $s\in S$, $t\in T$ defines the labelling $x_i=0$ for $i\in S$ and $x_i=1$ for $i\in T$. Give the edge $s\to i$ capacity $\theta_i(1)$ (it is cut exactly when $x_i=1$), the edge $i\to t$ capacity $\theta_i(0)$ (cut when $x_i=0$), after shifting both unaries by a constant so they are nonnegative, and the edge $i\to j$ capacity $B+C-A-D$ (cut exactly when $x_i=0$ and $x_j=1$). Every labelling corresponds to one cut whose capacity equals $E(x)$ minus a known constant, so the **minimum cut**, computed as a maximum flow by the max-flow min-cut theorem, is the minimum-energy labelling. Kolmogorov and Zabih (2004) proved that submodularity is also necessary for a binary pairwise energy to be representable this way (cited from knowledge). The ferromagnetic Ising model with arbitrary fields ($J_{ij}\ge0$) is submodular, so its MAP is easy while its partition function is #P-hard; an antiferromagnetic coupling violates the condition, and general non-submodular binary energies contain maximum cut, which is NP-hard. For more than two labels, **$\alpha$-expansion** (Boykov, Veksler and Zabih, 2001) repeatedly solves a binary problem "keep the current label or switch to $\alpha$", each move submodular when the pairwise term is a metric, and is within a factor of two of the optimum for the Potts model. Graph cuts were the workhorse of interactive segmentation (GrabCut) and stereo before learned models, and they remain the reference method for submodular post-processing.

### Laboratory: graph cuts against brute force

The laboratory implements the construction above with an Edmonds–Karp maximum flow, draws five random binary energies on a $4\times4$ grid with random submodular pairwise tables, and compares with brute force over all $2^{16}$ labellings. The cut found the brute-force minimum in all 5 cases, and the construction refused an antiferromagnetic table ($E(0,1)=E(1,0)=0$, $E(0,0)=E(1,1)=1$) because its required capacity is negative.

```python
def chapter48_graphcut_lab():
    import itertools
    from collections import deque
    import numpy as np
    def maxflow(cap, s, t):                                             # Edmonds-Karp
        n = len(cap); flow = np.zeros_like(cap); total = 0.0
        while True:
            prev = [-1] * n; prev[s] = s; q = deque([s])
            while q and prev[t] == -1:
                u = q.popleft()
                for v in range(n):
                    if prev[v] == -1 and cap[u, v] - flow[u, v] > 1e-12: prev[v] = u; q.append(v)
            if prev[t] == -1: return total, {v for v in range(n) if prev[v] != -1}
            v, bottleneck = t, np.inf
            while v != s: u = prev[v]; bottleneck = min(bottleneck, cap[u, v] - flow[u, v]); v = u
            v = t
            while v != s: u = prev[v]; flow[u, v] += bottleneck; flow[v, u] -= bottleneck; v = u
            total += bottleneck
    def graphcut(unary, pair):                                          # source side = label 0
        n = len(unary); s, t = n, n + 1; cap = np.zeros((n + 2, n + 2)); const = 0.0
        th = np.array(unary, dtype=float).copy()
        for (i, j), E in pair.items():
            A, B, C, D = E[0][0], E[0][1], E[1][0], E[1][1]
            if B + C < A + D - 1e-12: raise ValueError("not submodular: B + C < A + D")
            const += A; th[i, 1] += C - A; th[j, 1] += D - C; cap[i, j] += B + C - A - D
        for i in range(n):
            low = th[i].min(); const += low; cap[s, i] += th[i, 1] - low; cap[i, t] += th[i, 0] - low
        value, source_side = maxflow(cap, s, t)
        return np.array([0 if i in source_side else 1 for i in range(n)]), value + const
    def energy(x, unary, pair):
        return sum(unary[i][x[i]] for i in range(len(x))) + sum(E[x[i]][x[j]] for (i, j), E in pair.items())
    rng = np.random.default_rng(4805); side = 4; n = side * side; agree = 0
    for trial in range(5):
        unary = rng.normal(0, 1, (n, 2)); pair = {}
        for r in range(side):
            for c in range(side):
                i = r * side + c
                for j in ([i + 1] if c + 1 < side else []) + ([i + side] if r + 1 < side else []):
                    A, D = rng.normal(0, 0.5, 2); B, C = rng.normal(0, 0.5, 2)
                    excess = max(0.0, A + D - B - C) + rng.uniform(0, 1)
                    pair[(i, j)] = [[A, B + excess / 2], [C + excess / 2, D]]
        x_cut, e_cut = graphcut(unary, pair)
        e_min = min(energy(x, unary, pair) for x in itertools.product((0, 1), repeat=n))
        agree += bool(np.isclose(e_cut, e_min) and np.isclose(energy(x_cut, unary, pair), e_min))
    print(f"graph cut found the brute-force minimum over 2^{n} labellings in {agree} of 5 random submodular grids")
    try:
        graphcut(np.zeros((2, 2)), {(0, 1): [[1.0, 0.0], [0.0, 1.0]]})
    except ValueError as err:
        print("antiferromagnetic pair rejected:", err)
chapter48_graphcut_lab()
```

## Hidden Markov models: durations, identifiability and spectral learning

**Durations.** A state with self-transition probability $a$ is left after a geometric number of steps, $P(d)=(1-a)a^{d-1}$, with mean $1/(1-a)$ and its mode at $d=1$. Phonemes, gene segments and machine regimes have durations that peak away from one, which an HMM state cannot represent. Speech recognisers therefore chain several states per phone with left-to-right transitions, which makes durations a sum of geometrics (a negative-binomial-like law with a mode above one), and **hidden semi-Markov models** give each state an explicit duration distribution $p_j(d)$ at a cost of $O(TK^2D)$ for maximum duration $D$ in the straightforward recursion.

**Identifiability.** The likelihood of an HMM is invariant under relabelling the states, so parameters are identified at best up to permutation, and EM can converge to poor local optima (Chapter 10). A stronger statement holds under rank conditions: if the emission matrix $O$ (columns the emission distributions) has full column rank and the transition matrix $T$ is invertible, the joint distribution of three consecutive observations determines the HMM up to permutation. Hsu, Kakade and Zhang (2008) turned this into a learning algorithm without local optima. Use the column convention $T_{ij}=P(h_{t+1}=i\mid h_t=j)$ and define $A_x=T\thinspace\mathrm{diag}(O_{x,\cdot})$; then $P(x_1,\dots,x_t)=\mathbf 1^\top A_{x_t}\cdots A_{x_1}\pi$, using $\mathbf 1^\top T=\mathbf 1^\top$. The low-order moments are

$$
P_1=O\pi,\qquad P_{21}=OT\thinspace\mathrm{diag}(\pi)O^\top,\qquad P_{3x1}=OA_xT\thinspace\mathrm{diag}(\pi)O^\top,
$$

with $(P_{21})_{ij}=P(x_2=i,x_1=j)$ and $(P_{3x1})_{ij}=P(x_3=i,x_2=x,x_1=j)$. Let $U$ hold the top $m$ left singular vectors of $P_{21}$ ($m$ hidden states), so that $U^\top O$ is invertible, and set

$$
b_1=U^\top P_1,\qquad b_\infty=(P_{21}^\top U)^+P_1,\qquad B_x=(U^\top P_{3x1})(U^\top P_{21})^+ .
$$

With $M=T\thinspace\mathrm{diag}(\pi)O^\top$, which has full row rank, $U^\top P_{21}=(U^\top O)M$ and $U^\top P_{3x1}=(U^\top O)A_xM$, and $\big((U^\top O)M\big)^+=M^+(U^\top O)^{-1}$, so $B_x=(U^\top O)A_x(U^\top O)^{-1}$: each **observable operator** is the hidden operator $A_x$ in different coordinates. Likewise $b_1=(U^\top O)\pi$ and $b_\infty^\top=\mathbf 1^\top(U^\top O)^{-1}$. The similarity transforms cancel in the product, so

$$
P(x_1,\dots,x_t)=b_\infty^\top B_{x_t}\cdots B_{x_1}b_1,
$$

computed from moments by an SVD and linear algebra, with no EM. The price is statistical: sample moments are accurate to $O(N^{-1/2})$, the errors are amplified by $1/\sigma_m(P_{21})$, and the estimated "probabilities" can be negative. Tensor-decomposition methods (Anandkumar et al., 2014, cited from knowledge) recover the parameters $T$ and $O$ themselves.

**Hidden Markov models in 2020–2026.** Two lines keep HMMs current. Chiu and Rush (2020) scaled HMM language models to very large state spaces with exact inference, a compact parameterisation and regularisation, and reported better accuracy than earlier HMM and n-gram models while remaining short of neural models. More consequentially, HMMs serve as **tractable surrogates for constrained generation**: GeLaTo (Zhang et al., 2023) distils an HMM from a language model and uses it to compute the probability that a continuation will satisfy a lexical constraint, which the language model alone cannot do, and Ctrl-G (Zhang et al., 2024) generalises the constraints to deterministic finite automata, conditioning on the product of the HMM and the automaton by the forward algorithm. The authors report, for interactive text editing with a 7-billion-parameter model, a constraint-satisfaction rate in human evaluation more than 30% higher than GPT-4's (from the abstract). The mechanism is the one in this chapter: exact conditioning is possible because the forward algorithm on a chain is exact.

### Laboratory: observable operators and durations

The laboratory builds a two-state HMM over three symbols, forms the exact moments, and compares $b_\infty^\top B_{x_t}\cdots B_{x_1}b_1$ with the forward algorithm on all 81 sequences of length four: the largest difference was $1.7\times10^{-16}$. Estimated from 10,000 sampled triples, the largest relative error over those sequences was 0.153; from a million triples, 0.012, consistent with $N^{-1/2}$ scaling. A self-transition of 0.85 implied a mean duration of 6.667 steps, with the most likely duration one step (probability 0.15).

```python
def chapter48_spectral_hmm_lab():
    import itertools
    import numpy as np
    rng = np.random.default_rng(4806)
    m, n = 2, 3
    T = np.array([[0.85, 0.25], [0.15, 0.75]])                          # T[i, j] = P(h'=i | h=j)
    O = np.array([[0.7, 0.1], [0.2, 0.3], [0.1, 0.6]])                 # O[x, j] = P(x | h=j)
    pi = np.array([0.6, 0.4])
    def forward(seq):
        a = O[seq[0]] * pi
        for x in seq[1:]: a = O[x] * (T @ a)
        return a.sum()
    def operators(P1, P21, P3x1):
        U = np.linalg.svd(P21)[0][:, :m]
        return U.T @ P1, np.linalg.pinv(P21.T @ U) @ P1, [U.T @ P3 @ np.linalg.pinv(U.T @ P21) for P3 in P3x1]
    def spectral(seq, b1, binf, B):
        v = b1
        for x in seq: v = B[x] @ v
        return binf @ v
    P1 = O @ pi; P21 = O @ T @ np.diag(pi) @ O.T
    P3x1 = [O @ T @ np.diag(O[x]) @ T @ np.diag(pi) @ O.T for x in range(n)]
    ops = operators(P1, P21, P3x1); seqs = list(itertools.product(range(n), repeat=4))
    print(f"exact moments: max |spectral - forward| over {len(seqs)} sequences "
          f"{max(abs(spectral(s, *ops) - forward(s)) for s in seqs):.1e}")
    for N in (10_000, 1_000_000):
        h = (rng.random(N) < pi[1]).astype(int); X = []
        for _ in range(3):
            X.append((rng.random(N)[None] > np.cumsum(O[:, h], axis=0)).sum(0))
            h = (rng.random(N) < T[1, h]).astype(int)
        X = np.stack(X, 1)
        P1 = np.bincount(X[:, 0], minlength=n) / N
        P21 = np.zeros((n, n)); np.add.at(P21, (X[:, 1], X[:, 0]), 1); P21 /= N
        P3x1 = [np.zeros((n, n)) for _ in range(n)]
        for x in range(n):
            sel = X[:, 1] == x; np.add.at(P3x1[x], (X[sel, 2], X[sel, 0]), 1); P3x1[x] /= N
        ops = operators(P1, P21, P3x1)
        print(f"from {N:>9,} triples: max relative error {max(abs(spectral(s, *ops) - forward(s)) / forward(s) for s in seqs):.3f}")
    a = T[0, 0]; d = np.arange(1, 400)
    print(f"duration of state 0: mean {np.sum(d * (1 - a) * a ** (d - 1)):.3f} (1/(1-a) = {1 / (1 - a):.3f}), "
          f"P(d=1) = {1 - a:.2f} is the mode")
chapter48_spectral_hmm_lab()
```

## Structured prediction beyond the likelihood

### Label bias, made concrete

A maximum-entropy Markov model (MEMM) factorises $p(y\mid x)=\prod_tp(y_t\mid y_{t-1},x_t)$ with each factor normalised over the next label. Because every factor sums to one over its successors, the probability mass that enters a state must leave it, whatever the next observation says. A state with a single permitted successor passes on all its mass even if the observation contradicts that successor; more generally, states with low-entropy transition distributions ignore their observations. Lafferty, McCallum and Pereira (2001) called this the **label-bias problem** and introduced the CRF, which normalises once over whole sequences, as its cure. The minimal example has inputs "r i" (60% of training data, labels $1\to2$) and "r o" (40%, labels $4\to5$), where 1 can only be followed by 2 and 4 only by 5. Maximum-likelihood MEMM training sets $p(1\mid r)=0.6$ and $p(2\mid1,\cdot)=p(5\mid4,\cdot)=1$, so the second observation never matters and every input is labelled $1\to2$. A CRF with the same features scores whole paths and learns that "o" in second position points to the path through 5.

### Margins and loss-augmented inference

When the goal is a decision rather than a probability, structured models can be trained by margin objectives. With score $s_w(x,y)=w^\top\Phi(x,y)$ and a task loss $\Delta(y,y^\ast)$, the **structured hinge loss** (Tsochantaridis et al., 2005) is

$$
\ell(w)=\max_y\big[s_w(x,y)+\Delta(y,y^\ast)\big]-s_w(x,y^\ast).
$$

It is convex in $w$ (a maximum of linear functions minus a linear function), and it upper-bounds the loss of the prediction $\hat y=\arg\max_ys_w(x,y)$: since $s_w(x,\hat y)\ge s_w(x,y^\ast)$, $\ell\ge s_w(x,\hat y)+\Delta(\hat y,y^\ast)-s_w(x,y^\ast)\ge\Delta(\hat y,y^\ast)$. Its subgradient needs **loss-augmented inference**, the maximiser of $s_w+\Delta$; when $\Delta$ decomposes over positions, as the Hamming loss does, it is added to the unary scores and Viterbi solves it. The **structured perceptron** (Collins, 2002) is the special case with $\Delta=0$ and unit step, $w\leftarrow w+\Phi(x,y^\ast)-\Phi(x,\hat y)$. Compared with the CRF likelihood, margin training needs only MAP inference (usable when marginals are intractable but MAP is not, as with graph cuts) and targets the evaluation loss, but it produces no probabilities.

### Smoothing the maximum: differentiable dynamic programming

Viterbi's maximum is piecewise linear in the scores, so its gradient is the indicator of the best path and is zero almost everywhere with respect to anything upstream of a discrete choice. Replacing the maximum by a **smoothed maximum**,

$$
\max\nolimits_\gamma(s)=\gamma\log\sum_y\exp\big(s(y)/\gamma\big)=\max_{p\in\Delta}\big(p^\top s+\gamma H(p)\big),
$$

gives a function bounded by $\max_ys(y)\le\max\nolimits_\gamma(s)\le\max_ys(y)+\gamma\log\vert\mathcal Y\vert$, whose gradient with respect to the scores is the Gibbs distribution $p_\gamma(y)\propto e^{s(y)/\gamma}$. On a chain it is computed by the forward recursion with log-sum-exp at temperature $\gamma$, and its gradient with respect to the unary scores is the matrix of marginals at that temperature. At $\gamma=1$ this is $\log Z$ of the CRF; as $\gamma\to0$ it becomes the Viterbi score and its gradient concentrates on the Viterbi path. Mensch and Blondel (2018) generalised the construction to other strongly convex regularisers in place of the entropy, for example a squared norm, which yields sparse "marginals"; the same idea underlies soft dynamic time warping and structured attention. **Semi-Markov CRFs** apply the forward recursion over segments of length at most $L$, at cost $O(TLK^2)$.

### Laboratory: label bias, margins and smoothed Viterbi

The laboratory trains the MEMM by counting and the CRF by gradient ascent on the example above. The MEMM decoded "r o" as $1\to2$ and labelled the training set with sequence accuracy 0.60; the CRF decoded it as $4\to5$ with accuracy 1.00. On 200 random chains of length 6 with 3 labels, Hamming-loss-augmented Viterbi agreed with brute force in all 200 cases, and the structured hinge was at least the Hamming loss of the prediction in all 200. The smoothed maximum at $\gamma=1$, 0.1 and 0.01 was 9.5979, 7.6133 and 7.6035 against a Viterbi score of 7.6035, inside the bounds $[\max,\max+\gamma\log3^6]$; finite-difference gradients matched the enumerated marginals to $10^{-9}$; and the average marginal mass on the Viterbi labels rose from 0.723 to 0.984 to 1.000.

```python
def chapter48_structured_prediction_lab():
    import itertools
    import numpy as np
    from scipy.special import logsumexp
    paths = [(1, 2), (4, 5)]
    data = [(("r", "i"), (1, 2))] * 60 + [(("r", "o"), (4, 5))] * 40
    p_first = {1: 0.6, 4: 0.4}                                          # MEMM by counting: p(y1 | "r")
    p_next = {1: {2: 1.0}, 4: {5: 1.0}}                                 # the only successor gets probability 1
    memm = lambda x: max(paths, key=lambda y: p_first[y[0]] * p_next[y[0]][y[1]])
    feats = [(lab, o) for lab in (1, 2, 4, 5) for o in "rio"]; idx = {f: k for k, f in enumerate(feats)}
    def phi(x, y):
        v = np.zeros(len(feats))
        for lab, obs in zip(y, x): v[idx[(lab, obs)]] += 1
        return v
    theta = np.zeros(len(feats))
    for _ in range(300):
        g = np.zeros_like(theta)
        for x, y in data:
            s = np.array([theta @ phi(x, yy) for yy in paths]); p = np.exp(s - logsumexp(s))
            g += phi(x, y) - sum(pk * phi(x, yy) for pk, yy in zip(p, paths))
        theta += 0.1 * g / len(data) - 0.001 * theta
    crf = lambda x: max(paths, key=lambda y: theta @ phi(x, y))
    for name, decode in (("MEMM", memm), ("CRF", crf)):
        print(f"{name}: 'r o' -> {decode(('r', 'o'))}, sequence accuracy {np.mean([decode(x) == y for x, y in data]):.2f}")

    rng = np.random.default_rng(4807); T, K = 6, 3
    def viterbi(U, V):
        d = U[0].copy(); back = []
        for t in range(1, len(U)):
            s = d[:, None] + V; back.append(s.argmax(0)); d = s.max(0) + U[t]
        y = [int(d.argmax())]
        for b in reversed(back): y.append(int(b[y[-1]]))
        return tuple(y[::-1]), d.max()
    score = lambda U, V, y: sum(U[t, y[t]] for t in range(T)) + sum(V[y[t - 1], y[t]] for t in range(1, T))
    hamming = lambda a, b: sum(u != v for u, v in zip(a, b))
    same = bound = 0
    for _ in range(200):
        U, V = rng.normal(size=(T, K)), rng.normal(size=(K, K)); y_true = tuple(rng.integers(0, K, T))
        y_aug, _ = viterbi(U + (np.arange(K)[None, :] != np.array(y_true)[:, None]), V)
        brute = max(itertools.product(range(K), repeat=T), key=lambda y: score(U, V, y) + hamming(y, y_true))
        same += y_aug == brute
        hinge = score(U, V, y_aug) + hamming(y_aug, y_true) - score(U, V, y_true)
        bound += hinge >= hamming(viterbi(U, V)[0], y_true) - 1e-12
    print(f"loss-augmented Viterbi = brute force in {same}/200; hinge >= Hamming loss of the prediction in {bound}/200")

    U, V = rng.normal(size=(T, K)), rng.normal(size=(K, K))
    allp = list(itertools.product(range(K), repeat=T)); scores = np.array([score(U, V, y) for y in allp])
    def smooth(U, V, g):
        a = U[0] / g
        for t in range(1, T): a = U[t] / g + logsumexp(a[:, None] + V / g, axis=0)
        return g * logsumexp(a)
    y_star, best = viterbi(U, V)
    for g in (1.0, 0.1, 0.01):
        w = np.exp(scores / g - logsumexp(scores / g)); marg = np.zeros((T, K))
        for wk, y in zip(w, allp):
            for t in range(T): marg[t, y[t]] += wk
        fd = np.zeros((T, K)); eps = 1e-6
        for t in range(T):
            for k in range(K):
                E = np.zeros((T, K)); E[t, k] = eps
                fd[t, k] = (smooth(U + E, V, g) - smooth(U - E, V, g)) / (2 * eps)
        print(f"gamma={g:4.2f}: smoothed max {smooth(U, V, g):.4f}, bounds [{best:.4f}, {best + g * np.log(len(allp)):.4f}]; "
              f"|gradient - marginals| {np.abs(fd - marg).max():.1e}; marginal mass on Viterbi labels "
              f"{np.mean([marg[t, y_star[t]] for t in range(T)]):.3f}")
chapter48_structured_prediction_lab()
```

## Latent Dirichlet allocation and topic models

Latent Dirichlet allocation (LDA; Blei, Ng and Jordan, 2003) is the standard example of a directed graphical model with a nontrivial posterior, and it is still asked about in applied-science interviews, typically as "explain LDA", "derive the Gibbs update", "how do you choose the number of topics" or "LDA or embeddings for clustering customer reviews?". The abbreviation also denotes linear discriminant analysis (Chapter 7), which is unrelated; in an interview, confirm which one is meant.

### The generative model

A corpus has $D$ documents over a vocabulary of $V$ word types, and the model has $K$ topics. A **topic** $\phi_k\in\Delta^{V-1}$ is a probability distribution over the vocabulary, where $\Delta^{V-1}$ is the probability simplex. Each document $d$ has its own **topic proportions** $\theta_d\in\Delta^{K-1}$. The words of document $d$, $w_{d1},\dots,w_{dN_d}$, are generated as follows:

1. for each topic $k$, draw $\phi_k\sim\mathrm{Dir}(\beta\mathbf 1_V)$;
2. for each document $d$, draw $\theta_d\sim\mathrm{Dir}(\alpha\mathbf 1_K)$;
3. for each position $n$ in document $d$, draw a topic $z_{dn}\sim\mathrm{Cat}(\theta_d)$, then a word $w_{dn}\sim\mathrm{Cat}(\phi_{z_{dn}})$.

In plate notation, $\phi$ sits in a plate of size $K$, $\theta$ in a plate of size $D$, and $z,w$ in a plate of size $N_d$ nested in the document plate. The model is a **mixed-membership** model: a mixture of unigrams would give each document one topic, while LDA gives each *word* its own topic, so a review can be 60% about battery life and 40% about delivery. The document is a bag of words: word order is ignored, and $\theta_d$ makes the words of a document exchangeable but not independent.

**Why Dirichlet priors.** The Dirichlet $\mathrm{Dir}(a)$ has density proportional to $\prod_k\theta_k^{a_k-1}$ on the simplex and is conjugate to the categorical distribution: after observing counts $n_k$, the posterior is $\mathrm{Dir}(a+n)$. Conjugacy is what makes the collapsed sampler and the variational updates below closed-form. A symmetric concentration below one ($\alpha<1$) puts mass near the corners of the simplex, so each document uses few topics; $\beta<1$ makes each topic concentrate on few words. Typical values are $\alpha=50/K$ or $\alpha\approx0.1$ and $\beta\approx0.01$–$0.1$; Wallach, Mimno and McCallum (2009) showed that learning an *asymmetric* $\alpha$ (some topics more common than others) helps substantially, while an asymmetric $\beta$ does not.

**Relation to matrix factorisation.** The expected document–word matrix is $\mathbb E[W_{dw}]/N_d=\sum_k\theta_{dk}\phi_{kw}$: a nonnegative factorisation of the $D\times V$ word-frequency matrix into $D\times K$ and $K\times V$ stochastic matrices. Probabilistic latent semantic analysis (pLSA; Hofmann, 1999) fits the same factorisation by maximum likelihood without priors on $\theta_d$, so it has $DK$ free parameters that grow with the corpus and no generative model for a new document; LDA treats $\theta_d$ as a latent variable with a prior, which regularises and defines a model for unseen documents. NMF with the KL divergence objective has the same stationary points as pLSA (Ding, Li and Peng, 2008).

### Inference: why the posterior is intractable

Learning and using LDA require the posterior $p(\theta,\phi,z\mid w)$. Its normaliser is
$$
p(w\mid\alpha,\beta)=\int\int\prod_k p(\phi_k)\prod_d p(\theta_d)\prod_{n}\sum_{k}\theta_{dk}\phi_{k,w_{dn}}\thinspace d\theta\thinspace d\phi ,
$$
and the product of sums couples $\theta$ and $\phi$: expanding it gives $K^{N}$ terms for $N$ tokens. Two families of approximation are standard: Markov chain Monte Carlo, in practice collapsed Gibbs sampling (Griffiths and Steyvers, 2004), and variational inference (the original paper; online variational Bayes, Hoffman, Blei and Bach, 2010).

### Collapsed Gibbs sampling, derived

Because of conjugacy, $\theta$ and $\phi$ can be integrated out exactly, leaving a distribution over the topic assignments $z$ alone. Write $n_{dk}$ for the number of tokens in document $d$ assigned to topic $k$, $n_{kw}$ for the number of times word type $w$ is assigned to topic $k$ in the whole corpus, and $n_k=\sum_wn_{kw}$. Integrating a categorical likelihood against a Dirichlet prior gives the Dirichlet–multinomial marginal, $\int\prod_k\theta_k^{n_k}\mathrm{Dir}(\theta;a)\thinspace d\theta=B(a+n)/B(a)$, with $B(a)=\prod_k\Gamma(a_k)/\Gamma(\sum_ka_k)$. Hence
$$
p(z,w)=\prod_d\frac{B(n_{d\cdot}+\alpha)}{B(\alpha)}\prod_k\frac{B(n_{k\cdot}+\beta)}{B(\beta)} .
$$
The Gibbs sampler resamples one assignment $z_i$ (token $i$ in document $d$ with word $w$) from $p(z_i=k\mid z_{-i},w)\propto p(z_i=k,z_{-i},w)$. Let the superscript $-i$ denote counts with token $i$ removed. Setting $z_i=k$ increases $n_{dk}$, $n_{kw}$ and $n_k$ by one; all other factors are common to every $k$. Using $\Gamma(x+1)=x\Gamma(x)$, the document factor changes by $(n_{dk}^{-i}+\alpha)/(N_d-1+K\alpha)$ and the topic factor by $(n_{kw}^{-i}+\beta)/(n_k^{-i}+V\beta)$. The document denominator does not depend on $k$, so
$$
p(z_i=k\mid z_{-i},w)\propto\left(n_{dk}^{-i}+\alpha\right)\frac{n_{kw}^{-i}+\beta}{n_k^{-i}+V\beta}.
$$
The first factor says "topics already common in this document", the second "topics in which this word is common". After burn-in, point estimates follow from the posterior means given $z$: $\hat\phi_{kw}=(n_{kw}+\beta)/(n_k+V\beta)$ and $\hat\theta_{dk}=(n_{dk}+\alpha)/(N_d+K\alpha)$. Each sweep costs $O(NK)$ for $N$ tokens; the counts take $O(DK+KV)$ memory and the assignments $O(N)$.

Three practical points are asked about. First, **label switching**: the posterior is invariant to permuting topics, so averaging $\hat\phi$ across samples from different chains (or from a chain that has switched) is meaningless; use one sample after burn-in, or average within a chain only when the topics are stable. Second, **speed**: sparse samplers decompose the conditional into a smoothing bucket, a document bucket and a word bucket (SparseLDA; Yao, Mimno and McCallum, 2009), or use alias tables with Metropolis–Hastings corrections (AliasLDA, LightLDA), bringing the per-token cost to amortised $O(1)$ in $K$ and enabling millions of topics on clusters. Third, **parallelism**: approximate distributed LDA (Newman et al., 2009) samples document shards in parallel against stale global counts and merges the count differences, which is not an exact Gibbs sampler but works well in practice.

### Variational inference

Mean-field variational inference approximates the per-document posterior by $q(\theta_d,z_d)=\mathrm{Dir}(\theta_d;\gamma_d)\prod_n\mathrm{Cat}(z_{dn};\varphi_{dn})$ and maximises the evidence lower bound (Chapter 3). The coordinate updates, derived by taking expectations of the log joint under the other factors, are
$$
\varphi_{dnk}\propto\phi_{k,w_{dn}}\exp\left(\psi(\gamma_{dk})-\psi\left(\textstyle\sum_j\gamma_{dj}\right)\right),\qquad \gamma_{dk}=\alpha+\sum_n\varphi_{dnk},
$$
where $\psi$ is the digamma function and $\exp(\psi(\gamma_{dk})-\psi(\sum_j\gamma_{dj}))=\exp\mathbb E_q[\log\theta_{dk}]$. In the variational EM of the original paper the topics are point-estimated in the M-step, $\phi_{kw}\propto\sum_{d,n}\varphi_{dnk}\mathbb 1[w_{dn}=w]$; with a Dirichlet prior on topics they get their own Dirichlet factor $\lambda_k$ with $\lambda_{kw}=\beta+\sum_{d,n}\varphi_{dnk}\mathbb 1[w_{dn}=w]$. **Online variational Bayes** treats the update of $\lambda$ as a natural-gradient step and applies it on minibatches with a decreasing step size $\rho_t=(\tau_0+t)^{-\kappa}$, $\kappa\in(0.5,1]$, which satisfies the Robbins–Monro conditions; it handles streams of millions of documents and is the default in scikit-learn and gensim. The trade-off with Gibbs sampling: variational inference is deterministic, easy to parallelise and to stop, but it is biased (mean field underestimates posterior variance and is sensitive to initialisation); collapsed Gibbs is asymptotically exact, simple to implement and often gives slightly better held-out likelihood, but has no clear convergence test.

### Evaluation and the number of topics

**Held-out likelihood.** The probability of unseen documents requires integrating over $\theta$ for each, which is itself intractable; Wallach et al. (2009, "Evaluation methods for topic models") showed that the simple harmonic-mean estimator is badly biased and recommended importance sampling or the left-to-right estimator. A simple and honest alternative is **document completion**: estimate $\theta$ from the first half of each held-out document with $\phi$ fixed, then score the second half. Perplexity is $\exp(-\text{log-likelihood per token})$, the effective number of equally likely words; a uniform model over $V$ words has perplexity $V$.

**Interpretability is a separate criterion.** Chang et al. (2009, "Reading tea leaves") measured with human word-intrusion tasks that held-out likelihood can be *negatively* correlated with how interpretable the topics are. Topic **coherence** scores the co-occurrence of a topic's top words in a reference corpus, for instance the average normalised pointwise mutual information $\mathrm{NPMI}(w_i,w_j)=\log\frac{p(w_i,w_j)}{p(w_i)p(w_j)}\Big/\left(-\log p(w_i,w_j)\right)$ over pairs of top words; Röder, Both and Hinneburg (2015) compared many variants against human judgements. Choose $K$ by held-out likelihood or by coherence according to the purpose, and inspect topics by hand; for downstream use (topic proportions as classifier features), choose $K$ by the downstream validation metric.

**Nonparametric alternative.** The hierarchical Dirichlet process (Teh et al., 2006) places a Dirichlet-process prior over topics so that the number of topics used grows with the data; in practice it removes one hyperparameter but introduces concentration parameters that play a similar role.

### Laboratory: collapsed Gibbs on a corpus drawn from the model

The laboratory generates 300 documents of 60 tokens from an LDA model with four topics over a 40-word vocabulary (each true topic puts 80% of its mass on its own block of ten words), trains on 250 documents, and evaluates document completion on the other 50.

```python
import numpy as np, time
# Laboratory: latent Dirichlet allocation by collapsed Gibbs sampling, on a corpus drawn from the model itself.
lda_rng = np.random.default_rng(4801)
lda_K, lda_V, lda_D, lda_len = 4, 40, 300, 60
lda_alpha, lda_beta = 0.3, 0.05
# True topics: each concentrates on its own block of 10 words, with a little mass elsewhere.
lda_phi_true = np.full((lda_K, lda_V), 0.2 / (lda_V - 10))
for k in range(lda_K):
    lda_phi_true[k, 10 * k:10 * (k + 1)] = 0.8 / 10
lda_theta_true = lda_rng.dirichlet(np.full(lda_K, lda_alpha), size=lda_D)
lda_docs = []
for d in range(lda_D):
    z = lda_rng.choice(lda_K, size=lda_len, p=lda_theta_true[d])
    lda_docs.append(np.array([lda_rng.choice(lda_V, p=lda_phi_true[k]) for k in z]))
lda_train, lda_test = lda_docs[:250], lda_docs[250:]
```

```python
def lda_gibbs(docs, K, V, alpha, beta, sweeps, rng):
    """Collapsed Gibbs sampling: theta and phi are integrated out; only the topic of each token is sampled."""
    z = [rng.integers(K, size=len(doc)) for doc in docs]
    n_dk = np.zeros((len(docs), K)); n_kw = np.zeros((K, V)); n_k = np.zeros(K)
    for d, doc in enumerate(docs):
        for w, k in zip(doc, z[d]):
            n_dk[d, k] += 1; n_kw[k, w] += 1; n_k[k] += 1
    trace = []
    for s in range(sweeps):
        for d, doc in enumerate(docs):
            for i, w in enumerate(doc):
                k = z[d][i]
                n_dk[d, k] -= 1; n_kw[k, w] -= 1; n_k[k] -= 1          # remove the token's own assignment
                p = (n_dk[d] + alpha) * (n_kw[:, w] + beta) / (n_k + V * beta)
                k = rng.choice(K, p=p / p.sum())
                z[d][i] = k
                n_dk[d, k] += 1; n_kw[k, w] += 1; n_k[k] += 1
        phi = (n_kw + beta) / (n_k[:, None] + V * beta)
        theta = (n_dk + alpha) / (n_dk.sum(1, keepdims=True) + K * alpha)
        trace.append(np.mean([np.log(theta[d] @ phi[:, doc]).sum() / len(doc) for d, doc in enumerate(docs)]))
    return phi, theta, trace

t0 = time.time()
lda_phi, lda_theta, lda_trace = lda_gibbs(lda_train, lda_K, lda_V, lda_alpha, lda_beta, 60, np.random.default_rng(4802))
print(f"training log-likelihood per token: sweep 1 {lda_trace[0]:.3f}, sweep 10 {lda_trace[9]:.3f}, sweep 60 {lda_trace[-1]:.3f}"
      f" (true-parameter value {np.mean([np.log(lda_theta_true[d] @ lda_phi_true[:, doc]).sum()/len(doc) for d, doc in enumerate(lda_train)]):.3f}); {time.time()-t0:.1f} s")
# Topics are identified only up to permutation: match each learned topic to the closest true topic.
from itertools import permutations
lda_tv = lambda a, b: 0.5 * np.abs(a - b).sum()
lda_perm = min(permutations(range(lda_K)), key=lambda p: sum(lda_tv(lda_phi[p[k]], lda_phi_true[k]) for k in range(lda_K)))
print("total-variation distance of each matched topic:", [round(lda_tv(lda_phi[lda_perm[k]], lda_phi_true[k]), 3) for k in range(lda_K)])
print("top words of learned topics:", [sorted(np.argsort(-lda_phi[lda_perm[k]])[:5].tolist()) for k in range(lda_K)])

def lda_fold_in(doc, phi, alpha, sweeps, rng):
    """Held-out document: keep phi fixed, sample its topic assignments, return theta."""
    K = len(phi); z = rng.integers(K, size=len(doc)); n = np.bincount(z, minlength=K).astype(float)
    for _ in range(sweeps):
        for i, w in enumerate(doc):
            n[z[i]] -= 1
            p = (n + alpha) * phi[:, w]; z[i] = rng.choice(K, p=p / p.sum()); n[z[i]] += 1
    return (n + alpha) / (n.sum() + K * alpha)

def lda_perplexity(docs, phi, alpha, rng):
    # Document completion: estimate theta from the first half of each document, score the second half.
    ll, n = 0.0, 0
    for doc in docs:
        h = len(doc) // 2
        th = lda_fold_in(doc[:h], phi, alpha, 20, rng)
        ll += np.log(th @ phi[:, doc[h:]]).sum(); n += len(doc) - h
    return np.exp(-ll / n)
lda_unigram = (np.bincount(np.concatenate(lda_train), minlength=lda_V) + 1) / (sum(map(len, lda_train)) + lda_V)
lda_unigram_pp = np.exp(-np.mean(np.log(lda_unigram[np.concatenate([d[len(d)//2:] for d in lda_test])])))
print(f"held-out perplexity: unigram {lda_unigram_pp:.1f}, LDA K=4 {lda_perplexity(lda_test, lda_phi, lda_alpha, np.random.default_rng(4803)):.1f},"
      f" true model {lda_perplexity(lda_test, lda_phi_true, lda_alpha, np.random.default_rng(4803)):.1f} (vocabulary {lda_V})")
for K_try in (2, 8):
    phi_k, _, _ = lda_gibbs(lda_train, K_try, lda_V, lda_alpha, lda_beta, 40, np.random.default_rng(4804))
    print(f"held-out perplexity with K={K_try}: {lda_perplexity(lda_test, phi_k, lda_alpha, np.random.default_rng(4803)):.1f}")
```

The run prints the following. The training log-likelihood per token rises from $-3.683$ after the first sweep to $-3.457$ after ten and $-3.335$ after sixty. It ends slightly *above* the value under the true parameters ($-3.352$), because each training document's $\hat\theta_d$ is fitted to that document's own words; this is in-sample optimism, and it is why held-out evaluation is needed. The matched topics are within total-variation distance 0.08–0.12 of the true ones, and the five most probable words of each learned topic all fall in the correct block of ten. On held-out completion, the unigram model has perplexity 40.0 (equal to $V$, because every word type is equally frequent overall), LDA with $K=4$ reaches 31.2, and the true model 30.5. With $K=2$ the perplexity is 36.8; with $K=8$ it is 31.3, almost no worse than the correct $K$, because with $\alpha<1$ the surplus topics either split true topics or receive little mass. Held-out likelihood therefore detects too few topics much more sharply than too many, which is one reason $K$ is often chosen by coherence or downstream metrics in practice.

### LDA in an applied-science interview

When the question is "group customer reviews by what they discuss", LDA is a reasonable baseline with interpretable output, but the comparison to know is with embedding-based clustering: encode each review with a sentence encoder, reduce the dimension (for example with UMAP), cluster with HDBSCAN, and describe clusters by class-based TF-IDF terms (the BERTopic recipe; Grootendorst, 2022). Embeddings capture synonymy and word order and work on short texts where LDA's word co-occurrence statistics are too sparse; LDA gives each document a *mixture* of topics with a probabilistic model, scales cheaply, and its topics are directly word distributions. Neural topic models such as ProdLDA (Srivastava and Sutton, 2017) fit LDA-like models with an amortised variational encoder. Whatever the method, the hard parts are preprocessing (stop words, lemmatisation, removing boilerplate and very rare or very common terms), choosing the granularity with the business user, and validating that topics are stable across random seeds and time windows.

## Research state, 2020–2026

Graphical models are rarely the headline architecture in 2026, but their algorithms are embedded throughout modern systems, and interviews probe them there. CRF layers on top of pretrained encoders remain common for sequence labelling with hard label constraints, and libraries such as Torch-Struct (Rush, 2020) implement the forward, inside and semi-Markov recursions as differentiable batched operations, so that marginals come from automatic differentiation of $\log Z$ exactly as derived above. Whether a CRF layer still improves accuracy on top of a strong encoder is an empirical question per task; what it guarantees is that decoded sequences respect the transition constraints. Message passing has been hybridised with learning: neural enhanced belief propagation (Satorras and Welling, 2020) runs a graph neural network on the factor graph alongside BP and lets it correct the messages at every iteration, aiming at both loops and model misspecification, and Chapter 49 treats message-passing networks as learned inference in general. Hidden Markov models have returned as tractable components for constrained decoding of large language models (GeLaTo and Ctrl-G, above). Continuous structure learning (NOTEARS and its successors) is now read with the varsortability caveat. The Kalman filter and its nonlinear descendants are developed for robotics in Chapter 155, and linear state-space recurrences reappear as neural sequence layers in Chapter 19.

## Implementation laboratory

```python
import numpy as np, itertools, torch
rng = np.random.default_rng(0)

# 1. Collider: A, C independent fair bits, B = A xor C.
samples = rng.integers(0, 2, size=(100_000, 2)); A, C = samples[:, 0], samples[:, 1]; B = A ^ C
print(f"corr(A,C) = {np.corrcoef(A, C)[0, 1]:+.3f}; given B=0: P(A=C) = {np.mean(A[B == 0] == C[B == 0]):.3f}")

# 2. Belief propagation on a random tree vs brute-force marginals.
K, n = 3, 7
edges = [(i, int(rng.integers(0, i))) for i in range(1, n)]                    # random tree
phi = rng.uniform(0.2, 1.0, (n, K)); psi = {e: rng.uniform(0.2, 1.0, (K, K)) for e in edges}
nbr = {i: [] for i in range(n)}
for (i, j) in edges: nbr[i].append(j); nbr[j].append(i)
pot = lambda i, j: psi[(i, j)] if (i, j) in psi else psi[(j, i)].T            # psi(x_i, x_j)
msgs = {}
def msg(i, j):                                                                 # m_{i->j}(x_j), recursive on the tree
    if (i, j) not in msgs:
        prod = phi[i].copy()
        for k in nbr[i]:
            if k != j: prod = prod * msg(k, i)
        m = prod @ pot(i, j); msgs[(i, j)] = m / m.sum()
    return msgs[(i, j)]
bp = np.array([phi[i] * np.prod([msg(k, i) for k in nbr[i]], axis=0) for i in range(n)]); bp /= bp.sum(1, keepdims=True)
joint = np.zeros((K,) * n)
for x in itertools.product(range(K), repeat=n):
    joint[x] = np.prod([phi[i, x[i]] for i in range(n)]) * np.prod([psi[(i, j)][x[i], x[j]] for (i, j) in edges])
joint /= joint.sum()
brute = np.array([joint.sum(axis=tuple(a for a in range(n) if a != i)) for i in range(n)])
print("BP vs brute-force marginals, max error:", np.abs(bp - brute).max())

# 3. HMM: forward likelihood, posteriors, and Viterbi vs enumeration; Baum-Welch monotonicity.
K, V, T = 3, 4, 7
pi = rng.dirichlet(np.ones(K)); Atr = rng.dirichlet(np.ones(K), K); Bem = rng.dirichlet(np.ones(V), K)
x = rng.integers(0, V, T)
def forward_backward(pi, A, B, x):
    T = len(x); al = np.zeros((T, K)); be = np.ones((T, K)); c = np.zeros(T)
    al[0] = pi * B[:, x[0]]; c[0] = al[0].sum(); al[0] /= c[0]
    for t in range(1, T): al[t] = B[:, x[t]] * (al[t - 1] @ A); c[t] = al[t].sum(); al[t] /= c[t]
    for t in range(T - 2, -1, -1): be[t] = (A @ (B[:, x[t + 1]] * be[t + 1])) / c[t + 1]
    gamma = al * be
    xi = np.array([al[t][:, None] * A * (B[:, x[t + 1]] * be[t + 1])[None] / c[t + 1] for t in range(T - 1)])
    return np.log(c).sum(), gamma, xi
ll, gamma, xi = forward_backward(pi, Atr, Bem, x)
paths = list(itertools.product(range(K), repeat=T))
pj = np.array([pi[z[0]] * Bem[z[0], x[0]] * np.prod([Atr[z[t - 1], z[t]] * Bem[z[t], x[t]] for t in range(1, T)]) for z in paths])
post = np.zeros((T, K))
for z, p in zip(paths, pj):
    for t in range(T): post[t, z[t]] += p
print(f"HMM log-likelihood: forward {ll:.10f}, enumeration {np.log(pj.sum()):.10f}; posterior max error {np.abs(gamma - post / pj.sum()).max():.1e}")
def viterbi(pi, A, B, x):
    d = np.log(pi) + np.log(B[:, x[0]]); bp_ = []
    for t in range(1, len(x)):
        s = d[:, None] + np.log(A); bp_.append(s.argmax(0)); d = s.max(0) + np.log(B[:, x[t]])
    path = [int(d.argmax())]
    for b in reversed(bp_): path.append(int(b[path[-1]]))
    return path[::-1]
print("Viterbi path", viterbi(pi, Atr, Bem, x), "== enumeration argmax", list(paths[int(pj.argmax())]),
      "| per-position argmax", list(gamma.argmax(1)))
xs = [rng.integers(0, V, 50) for _ in range(20)]                               # Baum-Welch on 20 sequences
p_, A_, B_ = rng.dirichlet(np.ones(K)), rng.dirichlet(np.ones(K), K), rng.dirichlet(np.ones(V), K)
lls = []
for it in range(15):
    acc_pi, acc_A, acc_B, tot = np.zeros(K), np.zeros((K, K)), np.zeros((K, V)), 0.0
    for s in xs:
        l, g, xi_ = forward_backward(p_, A_, B_, s); tot += l
        acc_pi += g[0]; acc_A += xi_.sum(0)
        for t, v in enumerate(s): acc_B[:, v] += g[t]
    lls.append(tot); p_ = acc_pi / acc_pi.sum(); A_ = acc_A / acc_A.sum(1, keepdims=True); B_ = acc_B / acc_B.sum(1, keepdims=True)
print("Baum-Welch log-likelihood monotone:", all(b >= a - 1e-9 for a, b in zip(lls, lls[1:])), f"({lls[0]:.2f} -> {lls[-1]:.2f})")

# 4. Kalman filter equals exact Gaussian conditioning of the joint (constant-velocity model, position observed).
dt, T = 1.0, 6
F = np.array([[1, dt], [0, 1]]); H = np.array([[1.0, 0.0]]); Q = 0.05 * np.eye(2); R = np.array([[0.5]])
m0, P0 = np.zeros(2), np.eye(2)
z = [rng.multivariate_normal(m0, P0)]
for t in range(1, T): z.append(F @ z[-1] + rng.multivariate_normal(np.zeros(2), Q))
obs = np.array([H @ zt + rng.normal(0, np.sqrt(R[0, 0]), 1) for zt in z])[:, 0]
m, P = m0, P0
for t in range(T):
    if t > 0: m, P = F @ m, F @ P @ F.T + Q
    S = H @ P @ H.T + R; Kg = P @ H.T @ np.linalg.inv(S)
    m = m + (Kg @ (obs[t:t + 1] - H @ m)); IKH = np.eye(2) - Kg @ H; P = IKH @ P @ IKH.T + Kg @ R @ Kg.T   # Joseph form
# Batch: stack all states, build the joint covariance, and condition z_T on all observations.
Phi = [np.linalg.matrix_power(F, t) for t in range(T)]
Cz = np.zeros((2 * T, 2 * T))
for s in range(T):
    for t in range(T):
        c = Phi[s] @ P0 @ Phi[t].T + sum(Phi[s - k] @ Q @ Phi[t - k].T for k in range(1, min(s, t) + 1))
        Cz[2 * s:2 * s + 2, 2 * t:2 * t + 2] = c
Hb = np.kron(np.eye(T), H); Sxx = Hb @ Cz @ Hb.T + np.kron(np.eye(T), R); Szx = Cz[-2:] @ Hb.T
m_batch = Szx @ np.linalg.solve(Sxx, obs); P_batch = Cz[-2:, -2:] - Szx @ np.linalg.solve(Sxx, Szx.T)
print(f"Kalman vs batch Gaussian conditioning: mean error {np.abs(m - m_batch).max():.1e}, covariance error {np.abs(P - P_batch).max():.1e}")

# 5. Linear-chain CRF: log Z by forward algorithm vs enumeration; autograd of log Z gives the marginals.
T, K = 5, 3
U = torch.randn(T, K, dtype=torch.float64, requires_grad=True); Vt = torch.randn(K, K, dtype=torch.float64, requires_grad=True)
def logZ(U, Vt):
    a = U[0]
    for t in range(1, T): a = U[t] + torch.logsumexp(a[:, None] + Vt, 0)
    return torch.logsumexp(a, 0)
lz = logZ(U, Vt); lz.backward()
scores = torch.stack([sum(U[t, y[t]] for t in range(T)) + sum(Vt[y[t - 1], y[t]] for t in range(1, T))
                      for y in itertools.product(range(K), repeat=T)])
probs = torch.softmax(scores.detach(), 0); marg = torch.zeros(T, K, dtype=torch.float64)
for p, y in zip(probs, itertools.product(range(K), repeat=T)):
    for t in range(T): marg[t, y[t]] += p
print(f"CRF log Z: forward {lz.item():.10f}, enumeration {torch.logsumexp(scores, 0).item():.10f}; "
      f"d logZ / dU equals marginals: {torch.allclose(U.grad, marg)}")
```

**Measured results.** In 100,000 samples of the collider, the correlation of $A$ and $C$ was $-0.006$, consistent with independence, while given $B=0$ they were equal with frequency 1.000. Belief propagation on a random 7-node tree with 3 states matched brute-force marginals over all $3^7$ configurations to $4\times10^{-16}$. The scaled forward algorithm gave the HMM log-likelihood $-11.3801006892$, identical to enumeration over $3^7$ paths, and the smoothed posteriors matched to $8\times10^{-16}$. The Viterbi path equalled the enumerated maximum. In this instance it also coincided with the per-position maxima, which is not guaranteed in general. Baum–Welch on 20 random sequences increased the log-likelihood monotonically over 15 iterations, from $-1495.8$ to $-1386.3$. The Kalman filter with the Joseph-form update matched exact conditioning of the full joint Gaussian of states and observations to $2\times10^{-15}$ in the mean and $7\times10^{-16}$ in the covariance. The CRF forward algorithm reproduced $\log Z$ from enumeration over $3^5$ labellings, and the autograd gradient of $\log Z$ with respect to the unary scores equalled the enumerated marginals.

## Interview questions with model answers

**"Explain d-separation and explaining away."** Chains and forks are blocked by conditioning on the middle node. Colliders are blocked unless the collider or one of its descendants is conditioned on. Conditioning on a common effect makes independent causes dependent: observing a symptom and learning one cause lowers the probability of the other.

**"Why is exact inference hard in general and easy on trees?"** Variable elimination costs time exponential in the treewidth. On a tree each message summarizes an independent subtree, so two passes of belief propagation give all marginals in linear time.

**"Derive the forward algorithm."** Sum over the previous state: $\alpha_t(j)=B_j(x_t)\sum_i\alpha_{t-1}(i)A_{ij}$, using conditional independence of $x_t$ given $z_t$ and the Markov property. The result costs $O(TK^2)$. Normalize per step to avoid underflow.

**"Why can the sequence of per-position most likely states be an invalid path?"** Each position's marginal sums over different paths, so the combination need not be jointly probable or even possible. Viterbi maximizes the joint probability of the whole sequence.

**"Derive the Kalman update."** Form the joint Gaussian of the predicted state and the observation, then condition. The gain is $K=P^-H^\top(HP^-H^\top+R)^{-1}$, the mean moves by $K$ times the innovation, and the covariance shrinks by $KHP^-$.

**"What is the gradient of a CRF's log-likelihood?"** Observed feature counts minus expected feature counts under the model, with expectations from forward–backward marginals.

**"HMM or CRF for tagging?"** A CRF conditions on the whole input with arbitrary features and models label dependencies discriminatively, which is usually more accurate. An HMM is generative, can use unlabelled data through EM, and gives a joint model of the inputs.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Graphical-model questions remain common in research interviews and in quantitative and robotics roles, where filtering, sampling, and causal adjustment are everyday tools.

**Q1 (math). "Why does Viterbi run in $O(TK^2)$, and why must it be computed in log space?"** For an HMM with $K$ states and $T$ steps, the most probable path satisfies a dynamic-programming recursion: $\delta_t(j)=\max_i\delta_{t-1}(i)A_{ij}B_j(o_t)$, the probability of the best path ending in state $j$ at time $t$, with back-pointers to recover the path. Each step computes $K$ maxima over $K$ predecessors, so the cost is $O(TK^2)$, against $K^T$ for enumerating all paths. Products of hundreds of probabilities underflow in floating point, since $0.1^{400}=10^{-400}$ is below the smallest double, so Viterbi is computed with sums of log-probabilities, which also turns products into sums and the max-product algorithm into max-sum; the forward algorithm, which sums over paths, needs log-sum-exp in log space (Chapter 6, Q9) or per-step normalization. The laboratory checks Viterbi against brute-force enumeration on a small problem.

**Q2 (stats). "Compute $P(y\mid\mathrm{do}(x))$ when a variable $z$ confounds $x$ and $y$. How does it differ from $P(y\mid x)$?"** If $z$ causes both $x$ and $y$, and $x$ causes $y$, then conditioning on $x$ also changes the distribution of $z$, so $P(y\mid x)=\sum_zP(y\mid x,z)P(z\mid x)$ mixes the causal effect with the association through $z$. The interventional distribution sets $x$ by external action, cutting the arrow from $z$ to $x$, so $z$ keeps its marginal distribution: by the back-door adjustment formula, $P(y\mid\mathrm{do}(x))=\sum_zP(y\mid x,z)P(z)$, valid when $z$ blocks every back-door path from $x$ to $y$ and contains no descendant of $x$. The only difference is weighting by $P(z)$ instead of $P(z\mid x)$. In the laboratory's example, with a binary confounder that raises both the treatment rate and the outcome, the observational difference in outcome rates is $0.28$, almost three times the true causal effect of $0.10$, and the adjustment recovers $0.100$. This formula is the probabilistic core of the Simpson's paradox discussion in Chapter 4, Q7.

**Q3 (depth). "Why does Gibbs sampling mix slowly for strongly correlated variables?"** Gibbs sampling updates one variable at a time from its conditional distribution given the others. For a bivariate Gaussian with correlation $\rho$, the conditional of $x$ given $y$ has mean $\rho y$ and variance $1-\rho^2$, so each update can move only a distance of order $\sqrt{1-\rho^2}$ along a narrow ridge, while the distribution extends over a distance of order one along the ridge. The sequence of $x$ values is an autoregressive process with lag-one autocorrelation $\rho^2$ per sweep, so for $\rho=0.99$ the autocorrelation is $0.98$ and the effective sample size is about $1\%$ of the number of sweeps: about $(1-\rho^2)/(1+\rho^2)$ of them, by the AR(1) formula. Remedies are block updates of correlated variables, reparametrization (sampling uncorrelated combinations), and gradient-based samplers such as Hamiltonian Monte Carlo, which move along the ridge with long trajectories.

**Q4 (math). "Why does mean-field variational inference underestimate posterior variance?"** Mean-field VI approximates $p(z)$ by a product $q(z)=\prod_iq_i(z_i)$ minimizing $\mathrm{KL}(q\Vert p)$, the mode-seeking direction (Chapter 3, Q2). For a Gaussian target with precision matrix $\Lambda$, the optimal factor $q_i$ is Gaussian with variance $1/\Lambda_{ii}$, which is the conditional variance of $z_i$ given the others, not its marginal variance $(\Lambda^{-1})_{ii}$. Since conditioning reduces variance, $1/\Lambda_{ii}\le(\Lambda^{-1})_{ii}$, with equality only when $z_i$ is uncorrelated with the rest. For two variables with correlation $\rho$ and unit marginal variances, mean field gives variance $1-\rho^2$: for $\rho=0.9$, 0.19 instead of 1. The means are exact in the Gaussian case. Overconfident posteriors from mean-field VI matter in Bayesian deep learning (Chapter 55), where they lead to under-dispersed predictive uncertainty, and motivate full-rank or structured approximations.

**Q5 (depth). "When is a Kalman filter optimal, and what do you do when the system is nonlinear?"** For a linear system with Gaussian process and measurement noise, the Kalman filter computes the exact posterior mean and covariance of the state, which is the minimum mean-squared-error estimator; without Gaussianity it is still the best linear estimator. For nonlinear dynamics or measurements, the extended Kalman filter linearizes around the current estimate with Jacobians, which can diverge when the nonlinearity is strong relative to the uncertainty; the unscented Kalman filter propagates a set of sigma points through the nonlinear functions and refits a Gaussian, capturing the mean and covariance to second order without Jacobians; particle filters represent arbitrary distributions with weighted samples, at a cost that grows quickly with the state dimension because of weight degeneracy. Common practical failures are a mis-specified noise covariance (too small a process noise makes the filter ignore new measurements) and unmodelled delays between sensors (Chapter 26, Q6), detectable by checking that innovations are white and consistent with their predicted covariance.

**Q6 (depth). "What does loopy belief propagation compute?"** On trees, sum-product belief propagation computes exact marginals in two passes. On graphs with cycles, applying the same message updates iteratively ("loopy BP") has no guarantee of convergence, and when it converges, its fixed points correspond to stationary points of the Bethe free energy, an approximation to the true free energy (Yedidia, Freeman, and Weiss). The resulting beliefs are often accurate when cycles are long and interactions weak, which is why loopy BP decodes turbo and LDPC error-correcting codes close to the Shannon limit, and inaccurate, typically overconfident, on graphs with short cycles and strong couplings, where evidence is counted repeatedly around loops. Damping the message updates helps convergence. The connection to modern ML is that message-passing GNNs (Chapter 49) can be seen as learned versions of such updates.

**Q7 (depth). "Loopy belief propagation returned marginals on your grid model. How do you decide whether to trust them?"** Loopy BP's fixed points are stationary points of the Bethe free energy, which is exact on trees and approximate on graphs with cycles, so the answer depends on how strongly evidence circulates around loops. First check convergence: oscillating messages mean there is no stable Bethe solution reachable from this initialisation, and damping, $m\leftarrow(1-\lambda)F(m)+\lambda m$, keeps the fixed points while often restoring convergence. Second, quantify loop strength: the Mooij–Kappen spectral radius below one guarantees a unique fixed point and convergence; in this chapter's laboratory it was 0.93 when BP converged with marginal errors of 0.018 and 1.32 when it failed with errors of 0.35. Third, validate on a subproblem that can be solved exactly (a small window, or a tree obtained by deleting edges) or against long MCMC runs. Fourth, if a guarantee is needed, use tree-reweighted BP, whose concave entropy gives a unique optimum and an upper bound on $\log Z$, together with a mean-field or sampling lower bound. Finally, beware that BP's beliefs on short, strong loops are typically overconfident, because the same evidence is counted repeatedly.

**Q8 (math). "Why can you compute the exact MAP of a ferromagnetic Ising model with arbitrary fields in polynomial time, when its partition function is #P-hard?"** MAP is a minimisation of the energy, and for binary pairwise energies with $E_{ij}(0,1)+E_{ij}(1,0)\ge E_{ij}(0,0)+E_{ij}(1,1)$ (submodularity, which ferromagnetic couplings satisfy) every labelling corresponds to an $s$–$t$ cut whose capacity equals the energy up to a constant, with all capacities nonnegative. The minimum cut equals the maximum flow, computable in polynomial time. The partition function sums over all labellings instead of optimising, and no such structure makes the sum easy; counting problems are harder than optimisation problems in general. Antiferromagnetic couplings break submodularity, and the problem then contains maximum cut, which is NP-hard. The laboratory checks the construction against brute force on $2^{16}$ labellings.

**Q9 (math). "Learn a tree-structured distribution over $d$ discrete variables from data, and prove your method is optimal."** Fit maximum-likelihood conditional probabilities for any tree, and the log-likelihood becomes $N\sum_{(i,j)}\hat I(X_i;X_j)-N\sum_i\hat H(X_i)$; the entropy term does not depend on the tree. So the maximum-likelihood tree is the maximum-weight spanning tree under mutual-information weights (Chow–Liu), found by Kruskal's algorithm after computing $d(d-1)/2$ informations. Orientation is irrelevant because trees have no v-structures. Two follow-ups: the learned tree always has at least the true tree's training likelihood, so a missed edge reflects weak information, not a search failure; and adding a BIC penalty per edge turns the tree into a forest when some informations are below the noise level.

**Q10 (depth). "Explain label bias with a two-step example. Does a CRF fix it?"** In a locally normalised model each transition distribution sums to one, so a state with a single successor passes its full probability on regardless of the observation. With "r i" labelled $1\to2$ (60%) and "r o" labelled $4\to5$ (40%), the MEMM's choice is made at the first step, where both inputs look identical, so it labels every input $1\to2$. A CRF normalises over whole sequences, so the second observation's feature can lower the score of path $1\to2$ for "r o"; in the laboratory the CRF reached sequence accuracy 1.00 against the MEMM's 0.60. Global normalisation fixes this particular bias; it does not fix a weak encoder or labels missing from the transition structure.

**Q11 (depth). "How would you learn an HMM without EM's local optima?"** Use the method of moments. Under rank conditions (full-column-rank emissions, invertible transitions), the joint distribution of three consecutive observations identifies the HMM up to state permutation. The spectral algorithm of Hsu, Kakade and Zhang projects the pair and triple moment matrices onto the top singular subspace of $P_{21}$ and forms observable operators $B_x=(U^\top P_{3x1})(U^\top P_{21})^+$, which equal the hidden operators $T\thinspace\mathrm{diag}(O_x)$ up to a similarity, so sequence probabilities are products of $B_x$. It is consistent and needs only an SVD, but its sample efficiency is worse than maximum likelihood, errors scale with the inverse of the smallest relevant singular value, and estimated probabilities can be negative; a common recipe uses the moment estimate to initialise EM.

**Q12 (breadth). "Explain latent Dirichlet allocation and how you would fit it."** Each document has topic proportions $\theta_d\sim\mathrm{Dir}(\alpha)$, each topic is a word distribution $\phi_k\sim\mathrm{Dir}(\beta)$, and each token draws a topic from $\theta_d$ and then a word from that topic. The posterior over $\theta,\phi,z$ is intractable because the likelihood is a product of sums over topics. Fit it by collapsed Gibbs sampling, which integrates out $\theta$ and $\phi$ by conjugacy and resamples each token's topic with probability proportional to $(n_{dk}^{-i}+\alpha)(n_{kw}^{-i}+\beta)/(n_k^{-i}+V\beta)$, or by (online) mean-field variational inference. Evaluate by held-out likelihood via document completion and by topic coherence, which can disagree.

**Q13 (depth). "Your LDA topics change completely between two runs. Is the model broken?"** Not necessarily. The likelihood is invariant to permuting topics and is multimodal, so different seeds find different local optima and different labellings. Check stability by matching topics across runs (Hungarian matching on a distance between word distributions) and measuring how many are reproduced; unstable topics usually indicate too many topics, too little data per topic, or poor preprocessing (boilerplate, very frequent words). Remedies are fewer topics, more sweeps, better vocabulary filtering, learning an asymmetric $\alpha$, and reporting only topics that recur across seeds.

```python
# Checks for the interview answers of this section.
import numpy as np, itertools
rng = np.random.default_rng(0)

# Q1: Viterbi equals brute-force enumeration of all paths.
K, T = 3, 7; A = rng.dirichlet(np.ones(K), K); Bm = rng.dirichlet(np.ones(4), K); pi = rng.dirichlet(np.ones(K)); obs = rng.integers(0, 4, T)
lA, lB, lpi = np.log(A), np.log(Bm), np.log(pi)
delta = lpi + lB[:, obs[0]]; back = []
for t in range(1, T):
    scores = delta[:, None] + lA; back.append(scores.argmax(0)); delta = scores.max(0) + lB[:, obs[t]]
path = [int(delta.argmax())]
for bp in reversed(back): path.append(int(bp[path[-1]]))
path = path[::-1]
def logp(p): return lpi[p[0]] + lB[p[0], obs[0]] + sum(lA[p[t - 1], p[t]] + lB[p[t], obs[t]] for t in range(1, T))
best = max(itertools.product(range(K), repeat=T), key=logp)
print("Q1 Viterbi path equals brute force:", tuple(path) == best, " log-probabilities:", round(logp(path), 6), round(logp(best), 6))
print("Q1 0.1^400 in float64:", 0.1 ** 400)

# Q2: back-door adjustment recovers the causal effect; the naive contrast is biased.
n = 1_000_000; z = rng.random(n) < 0.5; x = rng.random(n) < np.where(z, 0.8, 0.2); y = rng.random(n) < 0.2 + 0.1 * x + 0.3 * z
naive = y[x].mean() - y[~x].mean()
adj = sum((y[x & (z == v)].mean() - y[~x & (z == v)].mean()) * np.mean(z == v) for v in (True, False))
print(f"Q2 true effect 0.100, naive difference {naive:.3f}, back-door adjusted {adj:.3f}")

# Q3: Gibbs autocorrelation for a bivariate Gaussian with rho = 0.99.
rho = 0.99; xs = []; xv = yv = 0.0
for _ in range(200_000):
    xv = rho * yv + np.sqrt(1 - rho ** 2) * rng.standard_normal(); yv = rho * xv + np.sqrt(1 - rho ** 2) * rng.standard_normal(); xs.append(xv)
xs = np.array(xs); ac = np.corrcoef(xs[:-1], xs[1:])[0, 1]
print(f"Q3 lag-1 autocorrelation {ac:.4f} (rho^2 = {rho ** 2:.4f}); ESS fraction (1-a)/(1+a) = {(1 - ac) / (1 + ac):.4f}")

# Q4: mean-field variance for a correlated Gaussian equals 1/Lambda_ii = 1 - rho^2.
r = 0.9; Sig = np.array([[1, r], [r, 1]]); Lam = np.linalg.inv(Sig)
print("Q4 mean-field variances:", np.round(1 / np.diag(Lam), 4), " true marginal variances:", np.diag(Sig))
```

## Exercises

**Exercise 48.1.** In $A\to B\to C\to D$ with $B\to E$, are $A$ and $D$ independent given $E$?

*Solution.* No. The only path from $A$ to $D$ is the chain $A\to B\to C\to D$, and neither $B$ nor $C$ is conditioned on, so the path is open. $E$ is a child of $B$ that is not on this path, and conditioning on it does not block the chain.

**Exercise 48.2.** Show that the Viterbi recursion computes the maximum joint probability.

*Solution.* Let $\delta_t(j)=\max_{z_{1:t-1}}p(x_{1:t},z_{1:t-1},z_t=j)$. The joint factorizes so that the last two factors depend only on $z_{t-1}$ and $z_t$. Therefore $\delta_t(j)=B_j(x_t)\max_i\delta_{t-1}(i)A_{ij}$, by distributing the maximum over the product (all factors are nonnegative). Induction from $\delta_1=\pi\odot B(x_1)$ gives the result.

**Exercise 48.3.** For a scalar Kalman filter with $F=H=1$, $Q=0$, and prior variance $P_0$, what is $P_t$ after $t$ observations with noise variance $R$?

*Solution.* Without process noise, the update gives $1/P_t=1/P_{t-1}+1/R$, so $P_t=\big(1/P_0+t/R\big)^{-1}$. This is the posterior variance of a mean from $t$ Gaussian observations.

**Exercise 48.4.** Why is a CRF's log-likelihood concave in its parameters when scores are linear in them?

*Solution.* $\log Z$ is a log-sum-exp of linear functions of the parameters, hence convex. The score of the observed sequence is linear, so the log-likelihood, linear minus convex, is concave. Its Hessian is minus the covariance of the features under the model.

**Exercise 48.5.** Two spins with coupling $J>0$ and no fields. Write the mean-field equations and find all their solutions. What are the exact marginals?

*Solution.* $m_1=\tanh(Jm_2)$, $m_2=\tanh(Jm_1)$. $m_1=m_2=0$ is always a solution; for $J>1$ two more appear, $m_1=m_2=\pm m^\ast$ with $m^\ast=\tanh(Jm^\ast)$, which have higher objective value. The exact marginals are uniform by symmetry, so for $J>1$ mean field picks one of two modes and reports a nonzero magnetisation that the true distribution does not have.

**Exercise 48.6.** For $\Theta=\begin{bmatrix}2&-1&0\\-1&2&-1\\0&-1&2\end{bmatrix}$, are $x_1$ and $x_3$ independent? Conditionally independent given $x_2$? Compute the partial correlation of $x_1$ and $x_2$.

*Solution.* $\Sigma=\Theta^{-1}$ has $\Sigma_{13}=1/4\ne0$, so they are dependent; $\Theta_{13}=0$, so they are conditionally independent given $x_2$. The partial correlation of $x_1,x_2$ is $-\Theta_{12}/\sqrt{\Theta_{11}\Theta_{22}}=1/2$.

**Exercise 48.7.** Give the graph-cut capacities for a Potts pair term $E_{ij}=w\thinspace\mathbb 1[x_i\ne x_j]$ with $w\ge0$.

*Solution.* $A=D=0$, $B=C=w$. The decomposition gives unary changes $+w$ to $\theta_i(1)$ and $-w$ to $\theta_j(1)$, and an edge $i\to j$ with capacity $2w$. Equivalently, without reparameterisation, edges $i\to j$ and $j\to i$ of capacity $w$ each, since exactly one of them is cut when the labels differ.

**Exercise 48.8.** Show that $\max_ys(y)\le\gamma\log\sum_ye^{s(y)/\gamma}\le\max_ys(y)+\gamma\log\vert\mathcal Y\vert$.

*Solution.* The sum contains the term $e^{\max s/\gamma}$ and has $\vert\mathcal Y\vert$ terms each at most that large. Taking $\gamma\log$ of $e^{\max s/\gamma}\le\sum\le\vert\mathcal Y\vert e^{\max s/\gamma}$ gives both inequalities.

**Exercise 48.9.** Derive the collapsed Gibbs conditional for LDA from $p(z,w)=\prod_dB(n_{d\cdot}+\alpha)/B(\alpha)\prod_kB(n_{k\cdot}+\beta)/B(\beta)$.

*Solution.* Fix all assignments except token $i$ (document $d$, word $w$). Setting $z_i=k$ adds one to $n_{dk}$, $n_{kw}$ and $n_k$. In $B(n_{d\cdot}+\alpha)=\prod_j\Gamma(n_{dj}+\alpha)/\Gamma(N_d+K\alpha)$, only $\Gamma(n_{dk}+\alpha)$ depends on $k$, and $\Gamma(n_{dk}^{-i}+1+\alpha)=(n_{dk}^{-i}+\alpha)\Gamma(n_{dk}^{-i}+\alpha)$ gives the factor $n_{dk}^{-i}+\alpha$. In $B(n_{k\cdot}+\beta)=\prod_v\Gamma(n_{kv}+\beta)/\Gamma(n_k+V\beta)$, the numerator contributes $n_{kw}^{-i}+\beta$ and the denominator $1/(n_k^{-i}+V\beta)$. All other factors are the same for every $k$, so $p(z_i=k\mid z_{-i},w)\propto(n_{dk}^{-i}+\alpha)(n_{kw}^{-i}+\beta)/(n_k^{-i}+V\beta)$.

**Exercise 48.10.** Why does document-completion perplexity barely penalise $K=8$ when the data have four topics, while it penalises $K=2$ heavily (36.8 against 31.2 in the laboratory)?

*Solution.* With $K=2$, the model cannot represent four distinct word distributions; every document's predictive distribution mixes at most two word distributions, each spread over two true blocks, so it assigns systematically too little probability to the words actually used. With $K=8$, the true model is (approximately) contained in the larger model: two learned topics can split one true topic, or extra topics can receive little mass because $\alpha<1$ favours sparse proportions. The predictive distribution of a held-out document is then close to the true one, and the extra variance of estimating more parameters costs little with 15,000 training tokens. The asymmetry is the usual one between underfitting (bias, which does not vanish with data) and mild overfitting (variance, which does).

## Fundamentals and follow-up

### Hidden states and observation likelihood

**Fundamentals.** Two hidden states have prior probabilities 0.4 and 0.6. An observation has conditional likelihood 0.5 in both states. What does observing it do to their relative probabilities?

**Follow-up.** In a two-state hidden Markov model, the current belief in state A is 0.8. The next-state chance of A is 0.75 from A and 0.25 from B. Update the belief after seeing an observation with likelihoods 0.6 in A and 0.2 in B.

### Worked solutions

**Fundamentals.** It doesn't change them. Both unnormalized probabilities are multiplied by the same positive factor, which cancels on normalization.

**Follow-up.** First predict A with probability $0.8\cdot0.75+0.2\cdot0.25=0.65$, leaving B at 0.35. Multiply by observation likelihoods to get joint weights 0.39 and 0.07. Normalize to get $0.39/(0.39+0.07)\approx0.848$. Prediction and conditioning are separate operations.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Koller and Friedman, *Probabilistic Graphical Models* (2009). For topic models: Blei, Ng and Jordan, "Latent Dirichlet allocation" (JMLR 2003); Griffiths and Steyvers, "Finding scientific topics" (PNAS 2004), which introduced the collapsed Gibbs sampler; Hoffman, Blei and Bach, "Online learning for latent Dirichlet allocation" (NeurIPS 2010); Wallach, Mimno and McCallum, "Rethinking LDA: why priors matter" (NeurIPS 2009); Wallach et al., "Evaluation methods for topic models" (ICML 2009); Chang et al., "Reading tea leaves: how humans interpret topic models" (NeurIPS 2009); Röder, Both and Hinneburg, "Exploring the space of topic coherence measures" (WSDM 2015); Teh et al., "Hierarchical Dirichlet processes" (JASA 2006); Blei, "Probabilistic topic models" (Communications of the ACM 2012), a readable survey. Bishop, *Pattern Recognition and Machine Learning* (2006), Chapters 8 and 13. Murphy, *Probabilistic Machine Learning: Advanced Topics* ([source B04](source:B04)), covers graphical models, state-space models, and inference. Pearl, *Probabilistic Reasoning in Intelligent Systems* (1988) and *Causality* (2009). Rabiner, "A tutorial on hidden Markov models" (Proc. IEEE 1989). Kalman (1960). Särkkä, *Bayesian Filtering and Smoothing* (2013). Lafferty, McCallum, and Pereira, "Conditional random fields" (ICML 2001). Sutton and McCallum, "An introduction to conditional random fields" (2012). Yedidia, Freeman, and Weiss on generalized belief propagation (2005). [Algorithms for Decision Making](source:B07) covers Bayesian networks and inference with code. The MIT 6.262 notes ([source:B19](source:B19)) cover Markov chains. Wainwright and Jordan, "Graphical models, exponential families, and variational inference" (2008). Mooij and Kappen, "Sufficient conditions for convergence of the sum-product algorithm" ([arXiv:cs/0504030](https://arxiv.org/abs/cs/0504030)). Wainwright, Jaakkola and Willsky on tree-reweighted bounds (2005). Chow and Liu (1968). Friedman, Hastie and Tibshirani, "Sparse inverse covariance estimation with the graphical lasso" (2008). Zheng et al., "DAGs with NO TEARS" ([arXiv:1803.01422](https://arxiv.org/abs/1803.01422)) and Reisach, Seiler and Weichwald, "Beware of the simulated DAG!" ([arXiv:2102.13647](https://arxiv.org/abs/2102.13647)). Kolmogorov and Zabih, "What energy functions can be minimized via graph cuts?" (2004); Boykov, Veksler and Zabih (2001). Hsu, Kakade and Zhang, "A spectral algorithm for learning hidden Markov models" ([arXiv:0811.4413](https://arxiv.org/abs/0811.4413)). Tsochantaridis et al. on structured SVMs (2005). Mensch and Blondel, "Differentiable dynamic programming for structured prediction and attention" ([arXiv:1802.03676](https://arxiv.org/abs/1802.03676)). Rush, "Torch-Struct" ([arXiv:2002.00876](https://arxiv.org/abs/2002.00876)). Chiu and Rush, "Scaling hidden Markov language models" ([arXiv:2011.04640](https://arxiv.org/abs/2011.04640)). Zhang et al., GeLaTo ([arXiv:2304.07438](https://arxiv.org/abs/2304.07438)) and Ctrl-G ([arXiv:2406.13892](https://arxiv.org/abs/2406.13892)). Satorras and Welling, "Neural enhanced belief propagation on factor graphs" ([arXiv:2003.01998](https://arxiv.org/abs/2003.01998)).
