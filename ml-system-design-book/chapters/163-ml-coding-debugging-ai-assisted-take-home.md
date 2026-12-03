# ML coding, numerical and debugging rounds, AI-assisted coding, and take-home work

Research-engineer and ML-engineer loops add coding rounds that are neither algorithm puzzles nor general software: implement a model component in NumPy or PyTorch, make a computation numerically safe, find the bugs in a training script, or, increasingly, solve a multi-file task with an AI assistant in the editor. Take-home projects and paid work trials, common at AI start-ups, extend the same skills over hours or days. Candidate reports for OpenAI describe a 60-minute ML coding round that was "always NumPy plus numerical stability", with tasks such as a fully vectorised 1-nearest-neighbour classifier without loops, a KL divergence for continuous distributions, and debugging a training script with subtle bugs. Google DeepMind and Anthropic research-engineering reports mention implementing Transformer components and training loops. Meta has introduced an AI-assisted coding round, reported since late 2025, that replaces one of the two onsite coding rounds for some engineering roles.

Chapters 60, 148–150 implement models from scratch at length. This chapter concentrates on what these rounds test: vectorisation, numerical safety, verification by gradient checks and reference implementations, systematic debugging, and the judgement required when an AI assistant writes part of the code. Every block runs in order in one namespace and every number in the text was printed by it.

## Vectorisation and the distance identity

"Implement $k$-nearest neighbours without Python loops" tests whether the candidate knows the identity
$$
\lVert a-b\rVert^2=\lVert a\rVert^2+\lVert b\rVert^2-2a^\top b ,
$$
which turns all $nm$ squared distances between $n$ test and $m$ training points into one matrix product of cost $O(nmd)$, dominated by a BLAS call, plus two vectors of squared norms broadcast against each other. Three follow-ups come next. *Selection*: the $k$ smallest distances per row are found with `argpartition` in $O(m)$ per row instead of sorting in $O(m\log m)$. *Memory*: the $n\times m$ matrix may not fit; process test points in blocks. *Numerics*: the identity subtracts large nearly equal numbers when points are far from the origin and close to each other, and in single precision this **catastrophic cancellation** can produce errors larger than the distances themselves, even negative squared distances. Clipping at zero hides the sign error but not the loss of precision; centring the data first (subtracting the mean, which does not change distances) removes most of the problem. The same issue appears on GPUs, where matrix products often run in reduced precision (TF32 when it is enabled, or bfloat16 under mixed precision): a nearest-neighbour search or a contrastive loss that relies on this identity should compute the final distances, or at least the candidates' distances, in float32 or float64.

## Stable softmax, cross-entropy and KL divergence

**Softmax and log-sum-exp.** $\mathrm{softmax}(z)_i=e^{z_i}/\sum_je^{z_j}$ overflows for large logits. Because softmax is invariant to adding a constant to all logits, subtract $m=\max_jz_j$ first: every exponent is then at most zero. The same shift gives $\log\sum_je^{z_j}=m+\log\sum_je^{z_j-m}$.

**Cross-entropy from logits.** Compute the loss in shifted coordinates. For logits $z$ and target index $y$, let $u=z-\max_j z_j$. Then the loss is $\log\sum_j e^{u_j}-u_y$. This form avoids taking the logarithm of an underflowed probability. It also avoids cancellation from restoring the common offset before subtracting the target logit. With two equal logits, the loss is $\log 2$ even when both logits are very large. Pass logits directly to a fused cross-entropy function. For binary outputs, compute $\log\sigma(x)=-\log(1+e^{-x})$ with `-logaddexp(0, -x)`.

**KL divergence.** For discrete distributions, $\mathrm{KL}(p\Vert q)=\sum_ip_i\log(p_i/q_i)$ with the conventions $0\log0=0$ and $\mathrm{KL}=\infty$ when some $q_i=0<p_i$; an implementation must handle both, not produce NaN. For continuous distributions, the KL is an integral. When densities are known, there is a closed form for Gaussians,
$$
\mathrm{KL}\left(\mathcal N(\mu_1,\sigma_1^2)\Vert\mathcal N(\mu_2,\sigma_2^2)\right)=\log\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12 ,
$$
and in general a Monte Carlo estimate $\frac1N\sum_i[\log p(x_i)-\log q(x_i)]$ with $x_i\sim p$, which is unbiased with standard error $\mathrm{sd}/\sqrt N$, or numerical quadrature in one or two dimensions. If only samples are available, KL must be estimated nonparametrically (for example with $k$-nearest-neighbour estimators), which is much harder and biased in high dimensions.

```python
import numpy as np
# Part 1: vectorised nearest neighbours without Python loops, and the numerical trap in the distance identity.
def pairwise_sq_dists(A, B):
    """||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b for all pairs, in O(nmd) with one matrix product."""
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d2, 0.0)                     # cancellation can make tiny distances slightly negative

def knn_predict(Xtr, ytr, Xte, k):
    d2 = pairwise_sq_dists(Xte, Xtr)
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k]          # O(m) selection per row instead of a full sort
    votes = ytr[idx]
    return np.array([np.bincount(v).argmax() for v in votes]) if k > 1 else votes[:, 0]

knn_rng = np.random.default_rng(1631)
Xtr, Xte = knn_rng.normal(size=(500, 20)), knn_rng.normal(size=(50, 20))
brute = np.array([[((a - b) ** 2).sum() for b in Xtr] for a in Xte])
assert np.allclose(pairwise_sq_dists(Xte, Xtr), brute)
# Far from the origin, the identity loses precision in float32: |a|^2 and |b|^2 are huge and nearly cancel.
off = (knn_rng.normal(size=(1, 20)) * 1e3).astype(np.float32)
P = (off + knn_rng.normal(size=(5, 20)).astype(np.float32) * 1e-2)
exact = ((P[:, None, :].astype(np.float64) - P[None, :, :]) ** 2).sum(-1)
ident32 = pairwise_sq_dists(P, P); centred32 = pairwise_sq_dists(P - P.mean(0), P - P.mean(0))
print(f"float32 relative error of off-diagonal distances: identity {np.abs(ident32 - exact)[~np.eye(5, dtype=bool)].max() / exact[~np.eye(5, dtype=bool)].min():.1e}, "
      f"after centring {np.abs(centred32 - exact)[~np.eye(5, dtype=bool)].max() / exact[~np.eye(5, dtype=bool)].min():.1e}")

# Part 2: stable log-sum-exp, softmax, cross-entropy from logits, and log-sigmoid.
def logsumexp(z, axis=-1):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def cross_entropy_from_logits(z, y):
    """Mean negative log probability for a batch of finite logits."""
    shifted = z - z.max(axis=1, keepdims=True)
    log_normalizer = np.log(np.exp(shifted).sum(axis=1))
    return np.mean(log_normalizer - shifted[np.arange(len(y)), y])

def log_sigmoid(x):
    return -np.logaddexp(0.0, -x)                 # log(1/(1+e^{-x})) without overflow for either sign

big = np.array([[1000.0, 999.0, -1000.0]])
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    naive_sm = np.exp(big) / np.exp(big).sum()
    naive_ce = -np.log(naive_sm[0, 2])
print(f"naive softmax {naive_sm.round(3).tolist()}, stable {softmax(big).round(3).tolist()}; "
      f"naive CE for class 2 {naive_ce}, stable {cross_entropy_from_logits(big, np.array([2])):.1f}")
equal_logits = np.array([[1e20, 1e20]])
assert np.isclose(cross_entropy_from_logits(equal_logits, np.array([0])), np.log(2))
with np.errstate(over="ignore", divide="ignore"):
    naive_ls = np.log(1 / (1 + np.exp(np.float64(800))))
print(f"log-sigmoid at -800: naive {naive_ls}, stable {log_sigmoid(np.array(-800.0)):.1f}")
assert np.isclose(cross_entropy_from_logits(big, np.array([0])), np.log(1 + np.exp(-1) + np.exp(-2000)))

# Part 3: KL divergence, discrete and continuous.
def kl_discrete(p, q):
    """KL(p||q) = sum p log(p/q), with 0 log 0 = 0 and +inf when q = 0 < p."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] == 0):
        return np.inf
    return float(np.sum(p[m] * np.log(p[m] / q[m])))

def kl_gauss(mu1, s1, mu2, s2):
    return np.log(s2 / s1) + (s1 ** 2 + (mu1 - mu2) ** 2) / (2 * s2 ** 2) - 0.5

kl_r = np.random.default_rng(1632)
x = kl_r.normal(0.5, 1.2, 200_000)
logp = -0.5 * ((x - 0.5) / 1.2) ** 2 - np.log(1.2); logq = -0.5 * x ** 2      # common constants cancel
mc = np.mean(logp - logq)
grid = np.linspace(-15, 15, 300_001); dx = grid[1] - grid[0]
p_pdf = np.exp(-0.5 * ((grid - 0.5) / 1.2) ** 2) / (1.2 * np.sqrt(2 * np.pi)); q_pdf = np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi)
quad = np.sum(p_pdf * (np.log(p_pdf) - np.log(q_pdf))) * dx
print(f"KL(N(0.5,1.2^2) || N(0,1)): closed form {kl_gauss(0.5, 1.2, 0, 1):.5f}, Monte Carlo {mc:.5f} "
      f"(+- {np.std(logp - logq) / np.sqrt(len(x)):.5f}), quadrature {quad:.5f}")
assert kl_discrete([0.5, 0.5, 0], [0.25, 0.25, 0.5]) == np.log(2) and kl_discrete([0.5, 0.5], [1, 0]) == np.inf
```

The printed results show each trap. For five float32 points about $10^3$ from the origin and $10^{-2}$ apart, the distance identity has a relative error of about $1.4\times10^3$ in the off-diagonal distances, so its nearest neighbours are meaningless; after centring, the error is $1.0\times10^{-7}$. The naive softmax of logits $(1000,999,-1000)$ returns NaN, and the naive cross-entropy for the third class is infinite, while the stable computations give $(0.731,0.269,0.000)$ and a finite loss of 2000.3. The naive log-sigmoid at $-800$ is $-\infty$, the stable one $-800.0$. For $\mathrm{KL}(\mathcal N(0.5,1.2^2)\Vert\mathcal N(0,1))$, the closed form and quadrature agree at 0.16268, and the Monte Carlo estimate from 200,000 samples is 0.16174 with standard error 0.00151, within one standard error.

## Attention from scratch, checked against a reference

"Implement multi-head self-attention" is the most common model-component task. The points examined are shapes (split $d$ into heads of size $d/H$ and transpose so heads become a batch dimension), the scaling by $\sqrt{d/H}$ (Chapter 16 explains why), the causal mask applied as $-\infty$ *before* the softmax (masking after it leaves rows that do not sum to one), and the output projection. The strongest way to show correctness in an interview is a test against an independent reference and a property test: here, agreement with `torch.nn.MultiheadAttention` given the same weights, and causality, checked by changing the last token and verifying that earlier outputs do not move.

## Manual backpropagation and gradient checking

Deriving and coding the backward pass of a small network tests understanding of the chain rule in matrix form (Chapter 2). For softmax cross-entropy the gradient with respect to the logits is $(p-\mathrm{onehot}(y))/n$ for a mean over $n$ examples; through a linear layer $z=hW+b$, $\nabla_W=h^\top\nabla_z$, $\nabla_b=\sum_i\nabla_{z_i}$ and $\nabla_h=\nabla_zW^\top$; through ReLU, the gradient is masked by $h_{\mathrm{pre}}>0$. The check is the central difference $(L(\theta+\epsilon e_i)-L(\theta-\epsilon e_i))/(2\epsilon)$, whose error is $O(\epsilon^2)$, compared with the analytic gradient by a *relative* difference; with double precision and $\epsilon=10^{-5}$, correct gradients agree to about $10^{-8}$ or better, while a wrong gradient typically disagrees at order one. Two cautions: use double precision for the check, and avoid points where a ReLU input is within $\epsilon$ of zero, where the function is not differentiable.

```python
import torch
# Part 4: multi-head attention from scratch in NumPy, checked against PyTorch.
def mha_numpy(x, Wq, Wk, Wv, Wo, n_heads, causal=True):
    """x: (T, d). Projections (d, d). Returns (T, d). Each head attends over d/n_heads dimensions."""
    T, d = x.shape; h = d // n_heads
    def heads(M):                                   # (T, d) -> (n_heads, T, h)
        return M.reshape(T, n_heads, h).transpose(1, 0, 2)
    q, k, v = heads(x @ Wq), heads(x @ Wk), heads(x @ Wv)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(h)  # (n_heads, T, T)
    if causal:
        scores = np.where(np.triu(np.ones((T, T), bool), 1), -np.inf, scores)
    weights = softmax(scores, axis=-1)
    out = (weights @ v).transpose(1, 0, 2).reshape(T, d)
    return out @ Wo

at_r = np.random.default_rng(1633)
T, d, H = 6, 16, 4
x = at_r.normal(size=(T, d)); Ws = [at_r.normal(size=(d, d)) / np.sqrt(d) for _ in range(4)]
ref = torch.nn.MultiheadAttention(d, H, bias=False, batch_first=True)
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.tensor(np.concatenate([W.T for W in Ws[:3]]), dtype=torch.float32))
    ref.out_proj.weight.copy_(torch.tensor(Ws[3].T, dtype=torch.float32))
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    y_ref = ref(*(torch.tensor(x[None], dtype=torch.float32),) * 3, attn_mask=mask, need_weights=False)[0][0].numpy()
print(f"multi-head attention: max difference from torch.nn.MultiheadAttention {np.abs(mha_numpy(x, *Ws, H) - y_ref).max():.1e}")
assert np.allclose(mha_numpy(x, *Ws, H), y_ref, atol=1e-5)
# Causality check: changing a future token must not change earlier outputs.
x2 = x.copy(); x2[-1] += 10
assert np.allclose(mha_numpy(x, *Ws, H)[:-1], mha_numpy(x2, *Ws, H)[:-1])

# Part 5: manual backpropagation through a two-layer network, verified by central finite differences.
def mlp_loss_and_grads(params, X, y):
    W1, b1, W2, b2 = params
    h_pre = X @ W1 + b1; h = np.maximum(h_pre, 0)                  # ReLU hidden layer
    z = h @ W2 + b2
    loss = cross_entropy_from_logits(z, y)
    g_z = softmax(z); g_z[np.arange(len(y)), y] -= 1; g_z /= len(y)  # d loss / d logits = (p - onehot)/n
    g_W2 = h.T @ g_z; g_b2 = g_z.sum(0)
    g_h = g_z @ W2.T; g_hpre = g_h * (h_pre > 0)
    g_W1 = X.T @ g_hpre; g_b1 = g_hpre.sum(0)
    return loss, [g_W1, g_b1, g_W2, g_b2]

bp_r = np.random.default_rng(1634)
X = bp_r.normal(size=(8, 5)); y = bp_r.integers(0, 3, 8)
params = [bp_r.normal(size=(5, 7)), bp_r.normal(size=7) * 0.1, bp_r.normal(size=(7, 3)), np.zeros(3)]
loss, grads = mlp_loss_and_grads(params, X, y)
worst = 0.0
for p, g in zip(params, grads):
    num = np.zeros_like(p)
    for i in np.ndindex(p.shape):
        old = p[i]; eps = 1e-5
        p[i] = old + eps; lp = mlp_loss_and_grads(params, X, y)[0]
        p[i] = old - eps; lm = mlp_loss_and_grads(params, X, y)[0]
        p[i] = old; num[i] = (lp - lm) / (2 * eps)
    worst = max(worst, np.abs(num - g).max() / max(1e-8, np.abs(num).max() + np.abs(g).max()))
print(f"manual backpropagation: worst relative difference from central differences {worst:.1e}")
assert worst < 1e-6
```

The NumPy attention agrees with PyTorch's to $3.4\times10^{-7}$ (single-precision rounding), satisfies the causality test, and the manual gradients agree with central differences to a relative difference of $5.0\times10^{-11}$.

## Debugging a training script

"Here is a training script; it does not work as well as it should. Find the bugs." The bugs in such rounds are rarely syntax errors; they are silent errors that change what is computed while the code still runs. A systematic method finds them faster than reading line by line:

1. **Check the initial loss.** With $C$ classes and a randomly initialised output layer, the first cross-entropy should be close to $\ln C$; a very different value indicates a wrong loss, wrong labels, or a bad initialisation.
2. **Overfit one small batch.** A correct model and pipeline drive the training loss on 32 examples close to zero within a few hundred steps. Failing this localises the bug to the model, loss or optimiser, not the data or generalisation.
3. **Inspect shapes and broadcasting** at the loss: an output of shape $(N,1)$ combined with targets of shape $(N,)$ broadcasts to $(N,N)$ in many element-wise losses, which runs without error and computes the wrong thing.
4. **Check the training loop's mechanics**: gradients zeroed every step, `model.train()` and `model.eval()` in the right places, the loss accumulated with `.item()` for logging, the scheduler stepped at the intended frequency, data shuffled.
5. **Check the data**: labels aligned with inputs after any sorting or filtering, normalisation statistics computed on the training set only, no overlap between training and validation.
6. **Monitor gradient norms and update ratios**: the ratio of update size to parameter size is typically around $10^{-3}$ per step; much larger means instability, much smaller a stalled optimiser.

The laboratory runs a correct script and then each of seven planted bugs alone, on a ten-class problem in 20 dimensions with 3,000 training and 1,000 validation examples.

```python
import torch, torch.nn as nn, torch.nn.functional as F
# Part 6: a training script with switchable planted bugs. Each bug is run alone; the symptoms are measured.
torch.set_num_threads(1)
def make_data(seed):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(10, 20, generator=g) * 1.0
    y = torch.randint(0, 10, (4000,), generator=g)
    X = centres[y] + torch.randn(4000, 20, generator=g) * 1.2
    return X[:3000], y[:3000], X[3000:], y[3000:]
dbg_Xtr, dbg_ytr, dbg_Xva, dbg_yva = make_data(1635)

def train(bugs=frozenset(), epochs=12, seed=1636):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 10))
    lr = 1.0 if "lr_too_high" in bugs else 0.05
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    Xtr, ytr = dbg_Xtr, dbg_ytr
    if "sorted_unshuffled" in bugs:                       # data sorted by label and never shuffled
        order = torch.argsort(ytr); Xtr, ytr = Xtr[order], ytr[order]
    total_loss = 0.0; first_loss = None
    for epoch in range(epochs):
        model.train()
        perm = torch.arange(len(Xtr)) if "sorted_unshuffled" in bugs else torch.randperm(len(Xtr))
        for s in range(0, len(Xtr), 64):
            idx = perm[s:s + 64]
            logits = model(Xtr[idx])
            if "double_softmax" in bugs:
                logits = F.softmax(logits, dim=1)             # CrossEntropyLoss applies log-softmax itself
            loss = F.cross_entropy(logits, ytr[idx])
            if first_loss is None:
                first_loss = loss.item()
            if "no_zero_grad" not in bugs:
                opt.zero_grad()
            loss.backward(); opt.step()
            total_loss = total_loss + (loss if "accumulate_graph" in bugs else loss.item())
    if "no_eval_mode" not in bugs:
        model.eval()                                       # disables dropout for evaluation
    with torch.no_grad():
        out = model(dbg_Xva)
        if "softmax_wrong_dim" in bugs:
            out = F.softmax(out, dim=0)                    # normalises over the batch, not over classes
        acc = (out.argmax(1) == dbg_yva).float().mean().item()
        if "no_eval_mode" in bugs:                         # with dropout active, predictions vary between calls
            acc2 = (model(dbg_Xva).argmax(1) == dbg_yva).float().mean().item()
            acc = (acc, acc2)
    keeps_graph = isinstance(total_loss, torch.Tensor) and total_loss.requires_grad
    return first_loss, acc, keeps_graph

print(f"first-batch loss {train()[0]:.3f}; ln(10) = {torch.log(torch.tensor(10.0)).item():.3f}")
for bugs in [(), ("no_zero_grad",), ("double_softmax",), ("lr_too_high",), ("sorted_unshuffled",),
             ("softmax_wrong_dim",), ("no_eval_mode",), ("accumulate_graph",)]:
    first, acc, graph = train(frozenset(bugs))
    acc_s = f"{acc:.3f}" if not isinstance(acc, tuple) else f"{acc[0]:.3f} and {acc[1]:.3f} on two passes"
    print(f"{(', '.join(bugs) or 'no bug'):20s} validation accuracy {acc_s}" + ("; loss total still holds the graph" if graph else ""))

# The first diagnostic: can the model overfit one small batch? A correct pipeline drives the loss near zero.
def overfit_one_batch(bugs=frozenset(), steps=300):
    torch.manual_seed(1637)
    model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    xb, yb = dbg_Xtr[:32], dbg_ytr[:32]
    for _ in range(steps):
        logits = model(xb)
        if "double_softmax" in bugs:
            logits = F.softmax(logits, dim=1)
        loss = F.cross_entropy(logits, yb); opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()
print(f"overfitting one batch of 32: final loss {overfit_one_batch():.4f} without bugs, "
      f"{overfit_one_batch(frozenset({'double_softmax'})):.4f} with the double softmax (floor log(1 + 9/e) = {float(torch.log(1 + 9 / torch.exp(torch.tensor(1.0)))):.4f})")
```

The first-batch loss is 2.431, close to $\ln10=2.303$, and the correct script reaches 0.940 validation accuracy. The bugs differ greatly in how visible they are:

| Bug | Validation accuracy | How it shows |
|---|---|---|
| none | 0.940 | — |
| `zero_grad` missing | 0.107 | gradients accumulate across steps; with momentum the effective step grows until training fails |
| softmax before `cross_entropy` | 0.941 | accuracy unaffected here, but the loss cannot fall below $\log(1+9/e)=1.4612$ and the outputs are badly calibrated |
| learning rate 20 times too high | 0.710 | unstable loss; would diverge with a less forgiving model |
| data sorted by label, not shuffled | 0.844 | each batch has one class; the model chases the latest class |
| softmax over the batch dimension at evaluation | 0.643 | predictions depend on the other examples in the batch |
| `model.eval()` missing | 0.917 and 0.927 on two passes | dropout active at evaluation: lower and non-deterministic accuracy |
| loss accumulated as a tensor | 0.940 | no accuracy change; the computation graph of every step is kept alive, so memory grows |

The two most instructive rows are those with *no* accuracy change. The double softmax is invisible in accuracy on this easy problem; the overfitting test exposes it at once, because the loss stalls exactly at the analytic floor: with the correct class's softmax-probability saturated at one and the others at zero, a second softmax gives the correct class probability $e/(e+9)$, so the loss cannot go below $\log(1+9/e)\approx1.4612$. The tensor accumulation is detected only by checking whether the running total still requires gradients, or by watching memory. A debugging round is passed by finding such bugs through checks, not by observing the final metric.

## The AI-assisted coding round

Meta introduced an onsite coding round in which the candidate works in a CoderPad environment with an AI assistant, reported from late 2025 for some software and ML engineering roles; reports describe a 60-minute multi-file project with existing code, tests and sometimes data, in which the candidate extends functionality or fixes failures, and the assistant can be asked questions and to propose code. Reports differ on which models are offered and on how widely the round is used, and none of this is published by Meta, so confirm the format with the recruiter. Other companies, including OpenAI and Anthropic, state that AI use depends on the assessment's instructions; in some rounds it is allowed, in many it is not.

What is reported to be evaluated, and what follows from first principles about such a round, is the same: understanding of the problem and the code, the quality of decisions, and verification, not the amount of code produced. A working method:

1. **Read before prompting.** Spend the first minutes reading the task, the existing code and the tests, and state the plan aloud. An interviewer cannot assess a candidate who delegates understanding to the assistant.
2. **Delegate bounded, checkable pieces.** Ask for a specific function with a stated signature, a test case, or an explanation of an unfamiliar API; avoid "solve the task".
3. **Review every suggestion as if it came from a junior colleague.** Read it, check edge cases and complexity, and run the tests. Assistants produce plausible code with off-by-one errors, wrong assumptions about input formats, and invented library functions.
4. **Keep tests running.** Run the test suite after each change; write a new test for each bug found.
5. **Narrate the judgement.** Say why a suggestion is accepted, modified or rejected. That narration is the main evidence the interviewer receives.

Practise by doing timed multi-file tasks (for example, extending the projects of Chapters 161 and 162) with an assistant, and reviewing afterwards which suggestions were wrong and how long it took to notice.

## Take-home assignments and work trials

AI start-ups and some laboratories use take-home projects or paid work trials instead of, or in addition to, live rounds. Reports describe research take-homes of several hours that ask the candidate to design and run a small experiment and write it up, and multi-day paid trials on a real codebase. The evaluation resembles a research review: is the question clear, is the experiment controlled, are the claims supported by the evidence, and is the code runnable and tested? A good submission has: a README stating the question, the approach, how to run it (one command), and the results with uncertainty; tests for the core logic; a fixed random seed and recorded environment; a short section on what did not work and what the candidate would do with more time; and honesty about limitations. Time limits are part of the evaluation: a submission that respects the stated budget and prioritises well is judged better than one that is more elaborate but took three times longer. In a work trial, the additional evidence is collaboration: asking good questions early, communicating progress, and leaving the codebase better documented.

## Interview questions with model answers

**"Your $k$-NN returns different neighbours in float32 and float64. Why?"** Most likely catastrophic cancellation in $\lVert a\rVert^2+\lVert b\rVert^2-2a^\top b$: if the data are far from the origin relative to their spread, the squared norms are large and their difference loses most significant digits in float32. Centre the data (distances are translation invariant), compute in float64, or compute differences directly for the final candidates.

**"Why does PyTorch's `cross_entropy` take logits rather than probabilities?"** The loss can be computed directly from shifted logits even when the target probability would underflow. For a batch of size $n$, the gradient with respect to each row of logits is the predicted probability vector minus the one-hot target, divided by $n$. Passing probabilities as logits applies softmax a second time and changes the objective.

**"The validation accuracy changes each time you evaluate the same checkpoint. What do you check?"** That the model is in evaluation mode (dropout and batch-normalisation statistics), that evaluation data are not shuffled with augmentation applied, that there is no randomness in decoding or sampling, and that non-deterministic GPU kernels do not change argmax ties; then compare two evaluations element by element to see which examples change.

## Exercises

**Exercise 163.1.** Write a blocked version of `pairwise_sq_dists` that never holds more than $B\times m$ distances in memory and returns the indices of the $k$ nearest training points for each test point.

*Solution.* Loop over test blocks of $B$ rows (a Python loop over $n/B$ blocks is acceptable; the inner work is vectorised): for each block, compute the $B\times m$ distances, take `argpartition(d2, k-1, axis=1)[:, :k]`, and sort those $k$ by distance if ordered neighbours are needed. Memory is $O(Bm)$ and time $O(nmd)$.

**Exercise 163.2.** Show that adding a constant $c$ to all logits leaves softmax unchanged, and explain why subtracting the maximum is the best choice of $c$.

*Solution.* $e^{z_i+c}/\sum_je^{z_j+c}=e^ce^{z_i}/(e^c\sum_je^{z_j})$. With $c=-\max_jz_j$, all exponents are at most zero, so nothing overflows, and the largest term is exactly $e^0=1$, so the denominator is at least one and never underflows to zero; any larger shift risks overflow, and any smaller one risks the whole sum underflowing.

**Exercise 163.3.** In the debugging laboratory, why does the missing `zero_grad` destroy training rather than merely slowing it?

*Solution.* Without zeroing, the gradient used at step $t$ is the sum of all gradients since the start, so its magnitude grows roughly linearly with $t$, and with momentum the update grows further. The effective learning rate therefore increases without bound, the parameters are thrown far from any minimum, and the model ends near chance (0.107 here, with ten classes). Gradient accumulation is legitimate only when done deliberately over a fixed number of micro-batches followed by a zeroing step (Chapter 40).

## Fundamentals and follow-up

### Numerical coding and tensor shapes

**Fundamentals.** A batch of three rows each contains two logits. Applying softmax per row returns what shape?

**Follow-up.** Give two tests for a stable row-wise softmax and explain why they detect different faults.

### Worked solutions

**Fundamentals.** It returns the same shape $(3,2)$. Each row has two probabilities that sum to one.

**Follow-up.** Compare the output on $[1000,1001]$ to the output on $[0,1]$. A common row shift cancels analytically, and the test checks overflow resistance. Then put very different rows in the same batch and compare their outputs with independent single-row calls. That check catches cross-row normalization or unintended mixing.

## Further reading

Reports on these rounds, read as indications: Hello Interview's compilation of OpenAI coding questions (2025); interviewing.io's and IGotAnOffer's pages on OpenAI, Anthropic and Google DeepMind; Sundeep Teki's guide to AI research-engineer interviews (2026); for Meta's AI-assisted round, the preparation guides by Hello Interview and others that describe the CoderPad format, which Meta has not documented publicly. On the methods: Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, 2002), for cancellation and stable summation; Karpathy, "A recipe for training neural networks" (2019), for the debugging checklist of overfitting one batch and checking the initial loss; the CS231n notes on gradient checking; Chapters 2, 6, 16 and 60 of this book.
