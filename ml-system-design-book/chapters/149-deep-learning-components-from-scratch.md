# Deep-learning training components and efficiency techniques from scratch

When you write a training component by hand, decide what you can calculate before running the code. For a loss, pick a prediction with an obvious gradient direction. For a normalisation layer, change one input and ask which other outputs should change with it. For a memory optimisation, count the arrays you save and the work you repeat. These checks are useful when a library comparison tells you something differs but gives you little clue about where to look.

The chapter moves from losses and normalisation through optimiser steps, numerical precision and activation memory. The later examples look at cached decoding, compression and preparing data for training. The labs use NumPy for the implementation where possible and check results against a formula or PyTorch's automatic differentiation. Run the lab blocks in order for the full check.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
torch.manual_seed(149); rng = np.random.default_rng(149)
torch.set_default_dtype(torch.float64)            # exact comparisons in the tests

def close(a, b, tol=1e-9):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=tol)
```

## Losses and their gradients

A loss measures the penalty for a prediction. Its derivative tells the optimiser how to change the prediction. For a real-valued target $y$ and a prediction $\hat y$, let $e=\hat y-y$ be the error. The squared loss $e^2/2$ has derivative $e$ with respect to the prediction. Large misses matter more because their gradient grows with their size. Squared loss matches the negative log-likelihood under additive Gaussian noise of fixed variance, up to scale and constants. Absolute loss $|e|$ instead matches fixed-scale Laplace noise, targets the conditional median and has derivative $\mathop{\mathrm{sign}}\nolimits (e)$ away from zero. At zero its derivative changes abruptly, so implementations choose a subgradient there.

Huber loss has a threshold $\delta>0$. For $|e|\le\delta$, it uses the usual quadratic $e^2/2$. For $|e|>\delta$, it uses $\delta(|e|-\delta/2)$. At the boundary, both formulas equal $\delta^2/2$, and their one-sided derivatives agree. Thus its derivative is $e$ clipped to the interval $[-\delta,\delta]$. The quadratic part provides a gradually shrinking gradient near zero, and the linear part keeps a large mistake from dominating the update.

For a binary label $y\in\lbrace0,1\rbrace$, let $z$ be the score before the sigmoid, called the logit, and $p=\sigma(z)=1/(1+e^{-z})$ the predicted probability of label one. Binary cross-entropy is $-y\log p-(1-y)\log(1-p)$. Substituting the sigmoid gives $y\log(1+e^{-z})+(1-y)\log(1+e^z)$. The function $\log(1+e^a)$ is called softplus. Its derivative with respect to $a$ is $\sigma(a)$. Applying the chain rule gives $(1-y)\sigma(z)-y\sigma(-z)=p-y$. The two-term form lets the code compute both loss and gradient directly from the logits. It can preserve the tiny loss of a confidently correct prediction even when the predicted probability itself rounds to one.

For $K$ classes, a one-hot target gives probability one to the observed class and zero to every other class. **Label smoothing** mixes that target with the uniform distribution at weight $\varepsilon$: the true class gets $1-\varepsilon+\varepsilon/K$ and each other class gets $\varepsilon/K$. **Focal loss** changes the weight of an example according to the model's probability $p_t$ for its actual label. It multiplies cross-entropy $-\log p_t$ by $(1-p_t)^\gamma$. At $\gamma=0$ this gives back cross-entropy. For $\gamma>0$, easy examples have $p_t$ near one and receive a much smaller loss. This can help when a dataset contains many easy negatives, as in dense object detection.

```python
def huber(e, delta=1.0):
    a = np.abs(e)
    return np.where(a <= delta, 0.5 * e ** 2, delta * (a - 0.5 * delta)), np.clip(e, -delta, delta)

def bce_logits(z, y):
    loss = y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z)
    positive_prob = np.exp(-np.logaddexp(0, -z))
    negative_prob = np.exp(-np.logaddexp(0, z))
    gradient = (1 - y) * positive_prob - y * negative_prob
    return loss, gradient

def ce_label_smoothing(z, y, eps):
    K = z.shape[1]; zmax = z.max(1, keepdims=True)
    logp = z - zmax - np.log(np.exp(z - zmax).sum(1, keepdims=True))
    target = np.full_like(z, eps / K); target[np.arange(len(y)), y] += 1 - eps
    loss = -(target * logp).sum(1).mean()
    grad = (np.exp(logp) - target) / len(y)                     # softmax minus smoothed target
    return loss, grad

def focal_binary(z, y, gamma=2.0):
    signed_logit = np.where(y == 1, z, -z)
    log_pt = -np.logaddexp(0, -signed_logit)
    one_minus_pt = -np.expm1(log_pt)
    return -(one_minus_pt ** gamma) * log_pt

extreme_logits = np.array([-1000.0, 1000.0, -1000.0, 1000.0])
extreme_labels = np.array([0.0, 1.0, 1.0, 0.0])
with np.errstate(over="raise", divide="raise", invalid="raise"):
    loss, grad = bce_logits(extreme_logits, extreme_labels)
    focal = focal_binary(extreme_logits, extreme_labels)
assert np.allclose(loss, [0.0, 0.0, 1000.0, 1000.0])
assert np.allclose(grad, [0.0, 0.0, -1.0, 1.0])
assert np.allclose(focal, loss)
easy_loss, easy_grad = bce_logits(np.array([40.0]), np.array([1.0]))
assert easy_loss[0] > 0 and easy_grad[0] < 0
assert np.isclose(easy_loss[0], np.exp(-40.0), rtol=1e-12, atol=0)

e = rng.normal(0, 2, 50)
l, g = huber(e)
et = torch.tensor(e, requires_grad=True); F.huber_loss(et, torch.zeros(50), reduction="sum", delta=1.0).backward()
assert close(l.sum(), F.huber_loss(torch.tensor(e), torch.zeros(50), reduction="sum").item()) and close(g, et.grad)
z = rng.normal(0, 3, 40); yb = rng.integers(0, 2, 40).astype(float)
l, g = bce_logits(z, yb)
zt = torch.tensor(z, requires_grad=True); F.binary_cross_entropy_with_logits(zt, torch.tensor(yb), reduction="sum").backward()
assert close(l.sum(), F.binary_cross_entropy_with_logits(torch.tensor(z), torch.tensor(yb), reduction="sum").item()) and close(g, zt.grad)
Z = rng.normal(size=(16, 5)); yk = rng.integers(0, 5, 16)
l, g = ce_label_smoothing(Z, yk, 0.1)
Zt = torch.tensor(Z, requires_grad=True); lt = F.cross_entropy(Zt, torch.tensor(yk), label_smoothing=0.1); lt.backward()
assert close(l, lt.item()) and close(g, Zt.grad)
# focal loss: gamma = 0 recovers cross-entropy; easy examples are down-weighted
assert close(focal_binary(z, yb, 0.0), bce_logits(z, yb)[0])
easy, hard = focal_binary(np.array([4.0]), np.array([1]))[0], focal_binary(np.array([-1.0]), np.array([1]))[0]
ratio_focal = easy / hard; ratio_ce = bce_logits(np.array([4.0]), np.array([1]))[0][0] / bce_logits(np.array([-1.0]), np.array([1]))[0][0]
assert ratio_focal < ratio_ce / 50
print("losses ok; easy/hard loss ratio: cross-entropy %.4f, focal %.6f" % (ratio_ce, ratio_focal))
```

### What label smoothing and focal loss optimise

**Label smoothing has a finite optimum.** With the smoothed target $q=(1-\varepsilon)e_y+\frac\varepsilon K\mathbf{1}$, the cross-entropy $-\sum_kq_k\log p_k$ is minimised over the probability simplex at $p=q$ (Gibbs' inequality: the cross-entropy equals $`H(q)+\mathrm{KL}(q\Vert p)`$). A softmax can represent $q$ exactly because every entry of $q$ is positive, so the optimal logits satisfy $z_y-z_k=\log(q_y/q_k)$ for every $k\neq y$:

```math
z_y-z_k=\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K}=\log\Big(1+\frac{K(1-\varepsilon)}{\varepsilon}\Big).
```

Without smoothing the gap is unbounded: the loss keeps falling as the logits grow, which is one mechanism of overconfidence. Smoothing gives a finite optimal gap (4.51 for $K=10$ and $\varepsilon=0.1$) for a single example with freely chosen logits. A common shift of the logits still leaves the probabilities unchanged. Two consequences are asked about. The minimum loss is the entropy $H(q)$, not zero (0.5003 nats for $K=10$, $\varepsilon=0.1$), so a loss near that floor is consistent with the model matching the smoothed targets. And because all wrong classes are pushed to the same probability $\varepsilon/K$, the relative logits of the wrong classes carry less information: Müller, Kornblith and Hinton (2019) found that label smoothing improves calibration and tightens the clusters of penultimate-layer representations, but that teachers trained with it distil worse students, since distillation relies on exactly that information.

**The focal-loss gradient.** For a binary label $y=1$ with $p=\sigma(z)$, the focal loss is $\ell=-(1-p)^\gamma\log p$. Using $dp/dz=p(1-p)$,

```math
\frac{d\ell}{dz}=p(1-p)\Big[\gamma(1-p)^{\gamma-1}\log p-\frac{(1-p)^\gamma}{p}\Big]=(1-p)^\gamma\big(\gamma p\log p-(1-p)\big),
```

which reduces to the cross-entropy gradient $p-1$ at $\gamma=0$. Relative to that gradient, each example is weighted by $(1-p)^\gamma\big(1+\gamma p\log(1/p)/(1-p)\big)$, which tends to zero as $p\to1$: well-classified examples stop contributing, which is the purpose of the loss for detection with many easy negatives.

**Focal loss is not a proper scoring rule.** A scoring rule is *proper* if, for a label that is 1 with probability $\eta$, the expected loss is minimised by predicting $p=\eta$ (Chapter 11). For the focal loss the expected risk $-\eta(1-p)^\gamma\log p-(1-\eta)p^\gamma\log(1-p)$ is minimised elsewhere for $\gamma>0$; computed numerically for $\eta=0.9$, the minimiser is 0.774 at $\gamma=1$, 0.694 at $\gamma=2$ and 0.647 at $\gamma=3$. In this example, the expected-loss optimum assigns the frequent label a smaller probability than its true rate. If the scores will be used as probabilities, measure calibration explicitly on held-out data before deciding whether to recalibrate. Mukhoti et al. (2020) explain the same effect from the other side: the focal loss upper-bounds $\mathrm{KL}(q\Vert\hat p)-\gamma H(\hat p)$, so minimising it also raises the entropy of the predictions, which counteracts the overconfidence of networks trained with cross-entropy and is why focal loss with a moderate $\gamma$ often improves calibration in practice.

The laboratory runs gradient descent on one example's logits with smoothing $\varepsilon=0.1$ over $K=10$ classes and recovers the predicted gap of 4.5109 and the loss floor of 0.5003 nats; it checks the focal-loss gradient against autograd for $\gamma=0,1,2$, and computes the risk minimisers above on a grid.

```python
# The label-smoothing optimum, the focal-loss gradient, and why focal loss is not a proper scoring rule.
ls_K, ls_eps = 10, 0.1
ls_z = np.zeros(ls_K); ls_y = 3
for _ in range(20000):                                      # gradient descent on one example's logits
    ls_z -= 1.0 * ce_label_smoothing(ls_z[None], np.array([ls_y]), ls_eps)[1][0]
ls_gap_pred = math.log(1 + ls_K * (1 - ls_eps) / ls_eps)
ls_gap = ls_z[ls_y] - np.delete(ls_z, ls_y).max()
ls_q = np.full(ls_K, ls_eps / ls_K); ls_q[ls_y] += 1 - ls_eps
ls_floor = -(ls_q * np.log(ls_q)).sum()                   # entropy of the smoothed target: the minimum loss
ls_loss = ce_label_smoothing(ls_z[None], np.array([ls_y]), ls_eps)[0]
assert abs(ls_gap - ls_gap_pred) < 1e-6 and abs(ls_loss - ls_floor) < 1e-9
def focal_grad(z, gamma):                                 # d/dz of -(1-p)^gamma log p with p = sigmoid(z), label 1
    p = 1 / (1 + np.exp(-z)); return (1 - p) ** gamma * (gamma * p * np.log(p) - (1 - p))
fz_r = np.random.default_rng(1491); fz = fz_r.normal(0, 3, 30)
for fz_gamma in (0.0, 1.0, 2.0):
    fzt = torch.tensor(fz, requires_grad=True); fp = torch.sigmoid(fzt)
    (-(1 - fp) ** fz_gamma * torch.log(fp)).sum().backward()
    assert close(focal_grad(fz, fz_gamma), fzt.grad)
def focal_optimum(eta, gamma):                            # minimise the expected focal loss of a Bernoulli(eta) label
    p = np.linspace(1e-4, 1 - 1e-4, 200001)
    risk = -eta * (1 - p) ** gamma * np.log(p) - (1 - eta) * p ** gamma * np.log(1 - p)
    return p[np.argmin(risk)]
fo = {g: focal_optimum(0.9, g) for g in (0.0, 1.0, 2.0, 3.0)}
assert abs(fo[0.0] - 0.9) < 1e-4 and fo[3.0] < fo[2.0] < fo[1.0] < 0.9
print("label smoothing (K=10, eps=0.1): logit gap %.4f (predicted %.4f), loss floor %.4f nats; "
      "focal gradient matches autograd; optimum for P(y=1)=0.9 at gamma 0,1,2,3: %s"
      % (ls_gap, ls_gap_pred, ls_floor, ", ".join("%.3f" % v for v in fo.values())))
```

### Check a classification loss with one extreme logit

A positive label with logit $z=-1000$ is an extremely wrong prediction. Its probability is $\sigma(-1000)$, which can round to zero. Taking the logarithm of that rounded probability yields an infinite loss. Instead, the exact expression is $\log(1+e^{-z})$, which equals about 1000 at this logit. Evaluate it with the log-sum-exp operation. For focal loss, write $s=z$ for a positive label and $s=-z$ for a negative label. Then the probability of the target class is $p_t=\sigma(s)$ and $\log p_t=-\log(1+e^{-s})$. Computing $1-p_t$ as $-\mathop{\mathrm{expm1}}\nolimits (\log p_t)$ retains accuracy when the model is very sure and the difference is small. The fixture checks both correct and incorrect extreme logits. [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).

## Batch normalisation, forward and backward

Consider one feature across a batch of $N$ examples. The input values are $x_1,\ldots,x_N$. Batch normalisation computes their mean $\mu=N^{-1}\sum_i x_i$, then the centered values $c_i=x_i-\mu$ and the batch variance $v=N^{-1}\sum_i c_i^2$. A small constant $\epsilon>0$ keeps the denominator positive. Define $r=(v+\epsilon)^{-1/2}$ and $\hat x_i=c_i r$. Finally, the layer learns a scale $\gamma$ and a shift $\beta$ for the feature and outputs $y_i=\gamma\hat x_i+\beta$. A layer with multiple features does this separately for each feature column.

Write $g_i$ for the gradient arriving from the rest of the model, $\partial L/\partial y_i$, and $u_i=\gamma g_i$ for the gradient with respect to $\hat x_i$. The scale gradient sums $g_i\hat x_i$ over inputs, and the shift gradient sums $g_i$. Calculating the input gradient takes more care because changing $x_j$ also changes the mean and variance used for all the other rows.

Start with $\partial c_i/\partial x_j=\mathbb{1}[i=j]-1/N$. When you differentiate the variance, the term from $-1/N$ drops out because the centered values sum to zero. This gives

```math
\frac{\partial v}{\partial x_j}=\frac{2c_j}{N},\qquad
\frac{\partial r}{\partial x_j}=-\frac{r^3c_j}{N}.
```

Use the product rule on $\hat x_i=c_i r$, then sum over $i$ with weights $u_i$. The resulting gradient is

```math
\frac{\partial L}{\partial x_j}
=r\left(u_j-\frac{1}{N}\sum_i u_i-\frac{\hat x_j}{N}\sum_i u_i\hat x_i\right).
```

The input gradient sums to zero over the batch because adding a common constant leaves the normalised inputs unchanged. The last term subtracts the part coming from the variance. For $\epsilon=0$ and positive variance, it removes sensitivity to a common positive rescaling exactly. Positive $\epsilon$ makes rescaling invariance approximate.

Inference uses fixed running statistics, so each example depends only on its own input. The implementation uses $v$ for the training forward pass and updates the running variance using $Nv/(N-1)$, which is why its training inputs need at least two rows. With small batches the statistics are noisy. Padding and variable-length sequences can also make it hard to define a representative batch per feature. LayerNorm instead computes the statistics across features of one row, and RMSNorm scales a row by its root mean square without subtracting its mean. [Ioffe and Szegedy, Batch Normalization, Section 3](https://proceedings.mlr.press/v37/ioffe15.html)

```python
class BatchNorm1d:
    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.g, self.b = np.ones(d), np.zeros(d); self.m, self.v = np.zeros(d), np.ones(d)
        self.mom, self.eps = momentum, eps
    def forward(self, x, train=True):
        if train:
            n = len(x)
            if n < 2:
                raise ValueError("training batch normalisation requires at least two rows")
            mu, var = x.mean(0), x.var(0)
            self.m = (1 - self.mom) * self.m + self.mom * mu
            self.v = (1 - self.mom) * self.v + self.mom * var * n / (n - 1)
        else:
            mu, var = self.m, self.v
        self.xhat = (x - mu) / np.sqrt(var + self.eps); self.std = np.sqrt(var + self.eps)
        return self.g * self.xhat + self.b
    def backward(self, gy):
        N = len(gy)
        self.dg = (gy * self.xhat).sum(0); self.db = gy.sum(0)
        return self.g / (N * self.std) * (N * gy - gy.sum(0) - self.xhat * (gy * self.xhat).sum(0))

x = rng.normal(2, 3, (32, 4)); gy = rng.normal(size=(32, 4))
bn = BatchNorm1d(4); bn.g = rng.normal(size=4); bn.b = rng.normal(size=4)
y = bn.forward(x); dx = bn.backward(gy)
tbn = torch.nn.BatchNorm1d(4); tbn.weight.data = torch.tensor(bn.g); tbn.bias.data = torch.tensor(bn.b)
xt = torch.tensor(x, requires_grad=True); yt = tbn(xt); yt.backward(torch.tensor(gy))
assert close(y, yt.detach()) and close(dx, xt.grad) and close(bn.dg, tbn.weight.grad) and close(bn.db, tbn.bias.grad)
assert close(bn.m, tbn.running_mean) and close(bn.v, tbn.running_var)
tbn.eval(); assert close(bn.forward(x, train=False), tbn(torch.tensor(x)).detach())
print("batch norm ok")
```

### RMSNorm and LayerNorm backward passes

RMSNorm operates on a row $x$ with $D$ features. It takes the inverse square root of the mean square plus a small constant, $r=(\frac1D\sum_jx_j^2+\epsilon)^{-1/2}$. Its output is $y=\gamma\odot\hat x$, where $\hat x=xr$ and $\odot$ denotes elementwise multiplication by the learned gains $\gamma$. With an incoming gradient $g$, let $u=\gamma\odot g$ be the gradient with respect to $\hat x$. Since $\partial r/\partial x_i=-\frac12r^3\cdot\frac{2x_i}D=-\frac{r^3x_i}{D}$,

```math
\frac{\partial\hat x_j}{\partial x_i}=r\delta_{ij}-\frac{r^3x_jx_i}{D},\qquad
\frac{\partial L}{\partial x_i}=\sum_ju_j\frac{\partial\hat x_j}{\partial x_i}=r\Big(u_i-\hat x_i\cdot\frac1D\sum_ju_j\hat x_j\Big),
```

and $\partial L/\partial\gamma=\sum g\odot\hat x$ summed over rows. LayerNorm subtracts the mean across features, so it has the same two backward corrections as the batch-normalisation derivation, with the feature axis in place of the batch axis. RMSNorm keeps the original mean. Its backward pass has a correction from the mean square and preserves sensitivity to shifts. With $\epsilon=0$ the Jacobian is $r(I-\hat x\hat x^\top/D)$, and since $\lVert\hat x\rVert^2=D$ in that case, it is $r$ times the orthogonal projection that removes the radial direction: the input gradient is exactly orthogonal to $x$, as scale invariance requires. With $\epsilon>0$ the invariance is only approximate, and the radial component is $\langle\partial L/\partial x,x\rangle=r\langle u,x\rangle\thinspace\epsilon/(\overline{x^2}+\epsilon)$, where $\overline{x^2}$ is the mean square of the row. For memory, the backward pass needs only $x$ (or $\hat x$) and one scalar $r$ per row, against two (the mean and $r$) for LayerNorm, and fused kernels recompute $\hat x$ rather than store it.

The laboratory checks the forward pass, the input gradient and the gain gradient against `torch.nn.functional.rms_norm` under autograd in float64, for $\epsilon=10^{-6}$ and $\epsilon=0$, and checks the formula for the radial component: it is at most $1.5\times10^{-6}$ with $\epsilon=10^{-6}$ and $3\times10^{-15}$ with $\epsilon=0$, as predicted.

```python
# RMSNorm forward and backward, checked against PyTorch, and its single correction term.
def rmsnorm_fwd(x, g, eps):
    r = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + eps); return g * x * r, r
def rmsnorm_bwd(gy, x, g, r):
    u = gy * g; xh = x * r                                 # gradient w.r.t. the normalised input, and x-hat
    dx = r * (u - xh * (u * xh).mean(-1, keepdims=True))   # one correction: the radial component
    dg = (gy * xh).reshape(-1, x.shape[-1]).sum(0)
    return dx, dg
rn_r = np.random.default_rng(1492)
rn_x = rn_r.normal(size=(4, 6, 32)) * 3; rn_g = rn_r.normal(size=32); rn_gy = rn_r.normal(size=(4, 6, 32))
for rn_eps in (1e-6, 0.0):
    rn_y, rn_rr = rmsnorm_fwd(rn_x, rn_g, rn_eps); rn_dx, rn_dg = rmsnorm_bwd(rn_gy, rn_x, rn_g, rn_rr)
    xt_ = torch.tensor(rn_x, requires_grad=True); gt_ = torch.tensor(rn_g, requires_grad=True)
    F.rms_norm(xt_, (32,), gt_, eps=rn_eps).backward(torch.tensor(rn_gy))
    assert close(rn_y, F.rms_norm(torch.tensor(rn_x), (32,), torch.tensor(rn_g), eps=rn_eps)) and close(rn_dx, xt_.grad) and close(rn_dg, gt_.grad)
    rn_radial = (rn_dx * rn_x).sum(-1)                     # <dx, x>
    rn_ms = (rn_x * rn_x).mean(-1)
    rn_pred = (rn_rr[..., 0] * (rn_gy * rn_g * rn_x).sum(-1) * rn_eps / (rn_ms + rn_eps))
    assert np.abs(rn_radial - rn_pred).max() < 1e-10
    print("RMSNorm eps=%g: matches torch (output, input and gain gradients); max |<dx, x>| = %.1e" % (rn_eps, np.abs(rn_radial).max()))
```

## Initialisation and signal propagation

For a linear layer $y=Wx$ with independent zero-mean weights of variance $\sigma_w^2$ and fan-in $n$, $\mathrm{Var}(y_i)=n\sigma_w^2\mathrm{Var}(x_j)$ when the inputs are independent with zero mean. Keeping the variance constant across layers requires $\sigma_w^2=1/n$; with ReLU, which zeroes half of the pre-activations, the second moment halves at each layer, so He initialisation uses $\sigma_w^2=2/n_{\text{in}}$. Xavier (Glorot) initialisation $\sigma_w^2=2/(n_{\text{in}}+n_{\text{out}})$ compromises between preserving forward activations and backward gradients for symmetric activations such as tanh. The laboratory measures the activation scale after 50 ReLU layers: with He initialisation it stays of order one, while a standard deviation of $0.5/\sqrt n$ instead of $\sqrt{2/n}$ shrinks the signal by $(0.25/2)^{25}\approx10^{-23}$. Residual connections and normalisation layers make very deep networks trainable even with imperfect initialisation, but scaling the residual branches (for example by $1/\sqrt{2L}$ for $L$ blocks) is still used in Transformers for stability (Chapter 18).

```python
def deep_relu_scale(std_fn, depth=50, width=256):
    h = rng.normal(size=(64, width))
    for _ in range(depth):
        W = rng.normal(0, std_fn(width), (width, width)); h = np.maximum(h @ W, 0)
    return np.sqrt((h ** 2).mean())

he = deep_relu_scale(lambda n: math.sqrt(2 / n)); small = deep_relu_scale(lambda n: 0.5 / math.sqrt(n))
assert 0.3 < he < 3 and small < 1e-15
print("RMS activation after 50 ReLU layers: He %.3f, too small %.1e" % (he, small))
```

## Optimisers, schedules and clipping

**Update rules.** With gradient $g_t$ and learning rate $\eta$:

- **SGD with momentum** keeps a velocity $v_t=\mu v_{t-1}+g_t$ and updates $\theta\leftarrow\theta-\eta v_t$. Momentum averages gradients over about $1/(1-\mu)$ steps, damping oscillation across steep directions and accelerating along shallow ones; on a quadratic with condition number $\kappa$, well-tuned heavy-ball momentum needs about $\sqrt\kappa$ times fewer iterations than plain gradient descent (Chapter 5). **Nesterov momentum** evaluates the gradient at the look-ahead point; in PyTorch's form the update uses $g_t+\mu v_t$.
- **Adagrad** accumulates squared gradients $G_t=G_{t-1}+g_t^2$ and divides by $\sqrt{G_t}+\epsilon$, giving rare features larger steps; its effective learning rate decays forever, which suits convex sparse problems and not deep networks.
- **RMSProp** replaces the sum by an exponential average $s_t=\rho s_{t-1}+(1-\rho)g_t^2$, keeping the per-coordinate scaling without the decay.
- **Adam** combines a momentum average $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ with RMSProp's $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, corrects their initialisation bias by dividing by $1-\beta^t$, and updates $\theta\leftarrow\theta-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. The bias correction matters in the first steps: without it $m_1=(1-\beta_1)g_1$ is ten times too small.
- **AdamW** applies weight decay directly, $\theta\leftarrow\theta-\eta\lambda\theta$, instead of adding $\lambda\theta$ to the gradient. In Adam, an L2 term in the gradient is divided by $\sqrt{\hat v}$, so parameters with large gradients are regularised less; decoupling restores uniform decay, which is why AdamW is the default for Transformers.

**Schedules.** Linear warmup over the first few hundred or thousand steps avoids large early updates while Adam's second-moment estimates are unreliable and the network is far from equilibrium; cosine decay $\eta_t=\eta_{\min}+\frac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T))$ then lowers the rate smoothly. **Gradient clipping by global norm** rescales all gradients by $\min(1,c/\lVert g\rVert)$, where $\lVert g\rVert$ is the norm of the concatenation of every parameter's gradient; clipping each tensor separately would change the update direction.

```python
def run_optimizer(name, steps=6, lr=0.05):
    theta = rng.normal(size=5); grads = [rng.normal(size=5) for _ in range(steps)]
    p = torch.tensor(theta.copy(), requires_grad=True)
    opt = {"momentum": lambda: torch.optim.SGD([p], lr=lr, momentum=0.9),
           "nesterov": lambda: torch.optim.SGD([p], lr=lr, momentum=0.9, nesterov=True),
           "adagrad": lambda: torch.optim.Adagrad([p], lr=lr, eps=1e-10),
           "rmsprop": lambda: torch.optim.RMSprop([p], lr=lr, alpha=0.99, eps=1e-8),
           "adam": lambda: torch.optim.Adam([p], lr=lr, betas=(0.9, 0.999), eps=1e-8),
           "adamw": lambda: torch.optim.AdamW([p], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)}[name]()
    th = theta.copy(); v = np.zeros(5); s = np.zeros(5); m = np.zeros(5)
    for t, g in enumerate(grads, 1):
        if name in ("momentum", "nesterov"):
            v = 0.9 * v + g if t > 1 else g.copy()
            th -= lr * (g + 0.9 * v if name == "nesterov" else v)
        elif name == "adagrad":
            s += g * g; th -= lr * g / (np.sqrt(s) + 1e-10)
        elif name == "rmsprop":
            s = 0.99 * s + 0.01 * g * g; th -= lr * g / (np.sqrt(s) + 1e-8)
        else:
            if name == "adamw": th -= lr * 0.1 * th                      # decoupled decay first
            m = 0.9 * m + 0.1 * g; s = 0.999 * s + 0.001 * g * g
            mh, sh = m / (1 - 0.9 ** t), s / (1 - 0.999 ** t)
            th -= lr * mh / (np.sqrt(sh) + 1e-8)
        p.grad = torch.tensor(g); opt.step()
    return close(th, p.detach().numpy(), 1e-10)

assert all(run_optimizer(n) for n in ["momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"])

def warmup_cosine(t, warmup, total, lr_max, lr_min=0.0):
    if t < warmup: return lr_max * (t + 1) / warmup
    q = (t - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * q))
sched = [warmup_cosine(t, 100, 1000, 3e-4) for t in range(1000)]
assert abs(max(sched) - 3e-4) < 1e-12 and math.isclose(sched[0], 3e-6) and sched[-1] < 1e-8

def clip_global(grads, c):
    norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads)); s = min(1.0, c / (norm + 1e-6))
    return [g * s for g in grads], norm
gs = [rng.normal(size=(3, 3)), rng.normal(size=4)]
ps = [torch.zeros(3, 3, requires_grad=True), torch.zeros(4, requires_grad=True)]
for p_, g_ in zip(ps, gs): p_.grad = torch.tensor(g_)
tn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
clipped, n_ = clip_global(gs, 1.0)
assert close(n_, tn.item()) and all(close(c_, p_.grad, 1e-6) for c_, p_ in zip(clipped, ps))
print("optimisers, schedule and clipping ok")
```

### What bounds an Adam step, and when $\epsilon$ takes over

Two properties of Adam's update $\Delta_t=\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$ are asked about when a run misbehaves, and both follow from the definitions. Ignore the bias corrections, which tend to one, and write $m_t=(1-\beta_1)\sum_s\beta_1^{t-s}g_s$ and $v_t=(1-\beta_2)\sum_s\beta_2^{t-s}g_s^2$ for one coordinate.

**The step is bounded, but not by $\eta$.** If the gradient has been zero and a single gradient $g$ arrives, $m=(1-\beta_1)g$ and $v=(1-\beta_2)g^2$, so the step is $\eta(1-\beta_1)/\sqrt{1-\beta_2}$, which is $3.16\eta$ for the default $\beta_1=0.9$, $\beta_2=0.999$. This is the bound Kingma and Ba give for the extreme case of a gradient that was zero at every earlier step, and it is why a sudden gradient spike after a quiet period moves a coordinate by several learning rates. It is not the worst case. Writing $m_t=\sum_sa_sg_s$ with $a_s=(1-\beta_1)\beta_1^{t-s}$ and $v_t=\sum_sb_sg_s^2$ with $b_s=(1-\beta_2)\beta_2^{t-s}$, the Cauchy–Schwarz inequality gives $\lvert m_t\rvert\le\sqrt{\sum_sa_s^2/b_s}\sqrt{v_t}$, and summing the geometric series when $\beta_1^2< \beta_2$,

```math
\frac{\lvert m_t\rvert}{\sqrt{v_t}}\le\frac{1-\beta_1}{\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}},
```

with equality when $g_s\propto a_s/b_s\propto(\beta_2/\beta_1)^{s}$, gradients of one sign growing by about 11 percent per step. For the defaults the supremum is $7.27\eta$. Steadily growing gradients are what a diverging run produces, so in exactly the situation where a smaller step is needed Adam's step can reach seven times the learning rate; this is one reason for gradient clipping and for warmup.

**When $\epsilon$ dominates.** For a constant gradient $g$, $\hat m=g$ and $\hat v=g^2$, so the step is $\eta\lvert g\rvert/(\lvert g\rvert+\epsilon)$: the full learning rate when $\lvert g\rvert\gg\epsilon$, half of it at $\lvert g\rvert=\epsilon$, and $\eta\lvert g\rvert/\epsilon$ when $\lvert g\rvert\ll\epsilon$, where Adam turns into plain SGD with learning rate $\eta/\epsilon$. With $\epsilon=10^{-8}$ this regime is reached by parameters with tiny gradients, such as rarely used embedding rows or the parameters of very wide layers, and $\epsilon$ is then a real hyperparameter rather than a guard against division by zero. Its placement also matters: PyTorch adds $\epsilon$ after dividing $\sqrt{v_t}$ by $\sqrt{1-\beta_2^t}$, while some implementations fold the bias correction into the learning rate and add $\epsilon$ to the uncorrected $\sqrt{v_t}$, which makes the effective $\epsilon$ larger by $1/\sqrt{1-\beta_2^t}$ in early steps (about 32 times at $t=1$); the two agree only once $\beta_2^t$ is negligible.

The laboratory confirms these numbers against `torch.optim.Adam`. The first step is $0.9999\eta$ for a gradient of $10^{-4}$; a gradient of 1 after 5,000 steps of $10^{-4}$ gives a step of $3.154\eta$ (the bound is $3.162\eta$); gradients growing by $\beta_2/\beta_1$ per step give $7.252\eta$, the supremum $7.270\eta$ times the remaining bias-correction factor; and the steady step for constant gradients of $10^{-3}$, $10^{-6}$, $10^{-8}$ and $10^{-10}$ is 1.000, 0.990, 0.500 and 0.010 times $\eta$.

```python
# The bound on Adam's per-coordinate step and the regime in which epsilon dominates.
def adam_steps(grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    th = 0.0; m = v = 0.0; steps = []
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        step = lr * (m / (1 - b1 ** t)) / (math.sqrt(v / (1 - b2 ** t)) + eps); th -= step; steps.append(step)
    return np.array(steps), th
ad_grads = np.r_[np.full(5000, 1e-4), 1.0]                # a long quiet period, then one large gradient
ad_steps, ad_th = adam_steps(ad_grads)
ad_p = torch.zeros(1, requires_grad=True); ad_opt = torch.optim.Adam([ad_p], lr=1e-3)
for g in ad_grads: ad_p.grad = torch.tensor([g]); ad_opt.step()
assert abs(ad_p.item() + ad_steps.sum()) < 1e-12
ad_bound = 1e-3 * (1 - 0.9) / math.sqrt(1 - 0.999)
assert math.isclose(ad_steps[0], 1e-3 * 1e-4 / (1e-4 + 1e-8)) and 0.97 * ad_bound < ad_steps[-1] <= ad_bound
ad_sup = (1 - 0.9) / math.sqrt((1 - 0.999) * (1 - 0.9 ** 2 / 0.999))       # Cauchy-Schwarz supremum of |m| / sqrt(v)
ad_grow = np.r_[np.zeros(5000), (0.999 / 0.9) ** np.arange(300)]            # gradients growing by beta2 / beta1 per step
ad_worst = adam_steps(ad_grow)[0][-1] / 1e-3
assert abs(ad_worst / (ad_sup * math.sqrt(1 - 0.999 ** len(ad_grow))) - 1) < 0.01
ad_small = {g: adam_steps(np.full(2000, g))[0][-1] / 1e-3 for g in (1e-3, 1e-6, 1e-8, 1e-10)}
assert ad_small[1e-3] > 0.99 and abs(ad_small[1e-8] - 0.5) < 0.01 and ad_small[1e-10] < 0.011
print("Adam: first step %.4g x lr; step after a spike %.3f x lr (spike bound %.3f); geometric growth %.3f x lr (supremum %.3f); steady step for constant g = 1e-3, 1e-6, 1e-8, 1e-10: %s x lr"
      % (ad_steps[0] / 1e-3, ad_steps[-1] / 1e-3, ad_bound / 1e-3, ad_worst, ad_sup, ", ".join("%.3f" % v for v in ad_small.values())))
```

## Weight decay on normalised weights: the rotational equilibrium

Weight decay is usually explained as regularisation, but for most weights of a modern network that explanation is wrong, and the correct one changes which parameters should be decayed and how $\lambda$ interacts with the learning rate. The mechanism is scale invariance.

**Scale invariance.** If a weight vector $w$ (a row of a linear layer followed by batch normalisation, or a whole matrix followed by layer normalisation) only enters the loss through a normalised output, then $L(cw)=L(w)$ for every $c>0$. Differentiating with respect to $c$ at $c=1$ gives $\langle\nabla L(w),w\rangle=0$: the gradient is orthogonal to the weight. Differentiating $L(cw)=L(w)$ with respect to $w$ gives $c\nabla L(cw)=\nabla L(w)$, so $\nabla L(cw)=\nabla L(w)/c$: the gradient shrinks as the weight grows. Only the direction $w/\lVert w\rVert$ matters, and the angle by which one step rotates it, about $\eta\lVert\nabla L(w)\rVert/\lVert w\rVert$, is $\eta\lVert\nabla L(\hat w)\rVert/\lVert w\rVert^2$ with $\hat w=w/\lVert w\rVert$. The *effective learning rate* of the direction is therefore $\eta/\lVert w\rVert^2$ (van Laarhoven, 2017; Chapter 5).

**Without weight decay the effective rate decays by itself.** Because the gradient is orthogonal to $w$, a gradient step changes the norm by Pythagoras, $\lVert w_{t+1}\rVert^2=\lVert w_t\rVert^2+\eta^2\lVert g_t\rVert^2$: the norm can only grow. With $\lVert g_t\rVert=c/\lVert w_t\rVert$ (a gradient of norm $c$ at unit norm), $N_t=\lVert w_t\rVert^2$ obeys $N_{t+1}=N_t+\eta^2c^2/N_t$, so $N_t^2\approx2\eta^2c^2t$ and the effective rate falls like $t^{-1/2}$, an implicit learning-rate schedule that the practitioner did not choose.

**With weight decay the norm reaches an equilibrium.** Decoupled decay multiplies $w$ by $1-\eta\lambda$ each step, so $N_{t+1}=(1-\eta\lambda)^2N_t+\eta^2c^2/N_t$. The fixed point satisfies $N^2\big(1-(1-\eta\lambda)^2\big)=\eta^2c^2$, that is

```math
\lVert w\rVert^\ast=\Big(\frac{\eta c^2}{\lambda(2-\eta\lambda)}\Big)^{1/4},\qquad
\tan\theta^\ast=\frac{\eta c/N^\ast}{1-\eta\lambda}=\frac{\sqrt{\eta\lambda(2-\eta\lambda)}}{1-\eta\lambda}\approx\sqrt{2\eta\lambda}.
```

The equilibrium angular update $\theta^\ast$ depends only on the product $\eta\lambda$, not on the gradient scale $c$: weights with large and small gradients end up at different norms but rotate at the same rate. Kosson, Messmer and Jaggi (ICML 2024) call this the *rotational equilibrium*, extend the analysis to AdamW and Lion (for AdamW the equilibrium is likewise independent of the gradient norm, whereas for Adam with an L2 term in the gradient it is not), argue that balanced rotation across layers is part of why decoupled decay helps, and propose optimiser variants that set the angular update directly, which reduces the need for warmup. The derivation assumes deterministic gradient norms; with stochastic gradients the same holds with $c^2$ replaced by $\mathbb{E}\lVert g\rVert^2$ at unit norm, and the norm fluctuates around the fixed point.

**Consequences for an implementation.** For scale-invariant weights, $\lambda$ acts as a control of the effective learning rate, so changing $\lambda$ without changing $\eta$ changes the training dynamics, and the time to reach equilibrium, of order $1/(\eta\lambda)$ steps, is a hidden warmup. Biases, normalisation gains and (often) embeddings are not scale invariant, and decaying them is genuine shrinkage towards zero that fights their purpose; this is why parameter groups exclude them from decay (Chapter 5). The laboratory checks the two invariance identities with autograd on a loss whose output is standardised over the batch, and then runs decoupled weight decay with gradients orthogonal to the weight. With $\eta=0.1$ and $\lambda=0.01$ the norms settle at 0.473 for $c=0.1$ and 4.729 for $c=10$, exactly the predicted values, while both rotate by 0.04473 radians per step, against $\sqrt{2\eta\lambda}=0.04472$. Without decay, after 20,000 steps the norm has grown to 14 (the prediction $(2\eta^2c^2t)^{1/4}$ is 14.1) and the rotation has slowed to 0.0049 radians per step.

```python
# Weight decay on scale-invariant weights converges to a rotational equilibrium.
re_r = np.random.default_rng(1493)
re_X = re_r.normal(size=(64, 16)); re_tgt = re_r.normal(size=64)
re_X_t, re_tgt_t = torch.tensor(re_X), torch.tensor(re_tgt)
re_loss_t = lambda w: ((re_X_t @ w / (re_X_t @ w).std(unbiased=False) - re_tgt_t) ** 2).mean()   # L(c w) = L(w)
re_w = torch.tensor(re_r.normal(size=16), requires_grad=True)
re_w3 = (3 * re_w).detach().requires_grad_()
re_g1 = torch.autograd.grad(re_loss_t(re_w), re_w)[0]; re_g3 = torch.autograd.grad(re_loss_t(re_w3), re_w3)[0]
assert abs(float(re_g1 @ re_w.detach())) < 1e-12 and close(re_g3, re_g1 / 3)            # gradient orthogonal to w, and 1/c at c w
def sgd_wd(c, eta, lam, steps=20000, seed=0):
    r = np.random.default_rng(seed); w = r.normal(size=50); norms, angles = [], []
    for _ in range(steps):
        d = r.normal(size=50); d -= (d @ w) / (w @ w) * w; d /= np.linalg.norm(d)   # gradient direction orthogonal to w
        g = c / np.linalg.norm(w) * d                                            # gradient norm scales as 1 / |w|
        w_new = (1 - eta * lam) * w - eta * g
        angles.append(math.acos(np.clip(w_new @ w / np.linalg.norm(w_new) / np.linalg.norm(w), -1, 1)))
        norms.append(np.linalg.norm(w_new)); w = w_new
    return np.array(norms), np.array(angles)
re_eta, re_lam = 0.1, 0.01
re_res = {c: sgd_wd(c, re_eta, re_lam) for c in (0.1, 10.0)}
for c, (nrm, ang) in re_res.items():
    pred_norm = (re_eta * c * c / (re_lam * (2 - re_eta * re_lam))) ** 0.25
    pred_ang = math.atan(math.sqrt(re_eta * re_lam * (2 - re_eta * re_lam)) / (1 - re_eta * re_lam))
    assert abs(nrm[-1] / pred_norm - 1) < 1e-6 and abs(ang[-1] / pred_ang - 1) < 1e-6
re_nowd = sgd_wd(10.0, re_eta, 0.0)
print("scale-invariant loss: <grad, w> = %.1e. Equilibrium norms %.3f (c=0.1) and %.3f (c=10), predicted %.3f and %.3f; "
      "angular update %.5f rad for both (sqrt(2 eta lambda) = %.5f); without decay the norm reaches %.0f and the angle %.5f"
      % (float(re_g1 @ re_w.detach()), re_res[0.1][0][-1], re_res[10.0][0][-1], (re_eta * 0.01 / (re_lam * (2 - re_eta * re_lam))) ** 0.25,
         (re_eta * 100 / (re_lam * (2 - re_eta * re_lam))) ** 0.25, re_res[10.0][1][-1], math.sqrt(2 * re_eta * re_lam), re_nowd[0][-1], re_nowd[1][-1]))
```

## Averaging the weights

Many training recipes evaluate an exponential moving average of the weights, $\bar\theta_t=\beta\bar\theta_{t-1}+(1-\beta)\theta_t$ with $\beta$ between 0.99 and 0.9999, rather than the weights themselves: diffusion models (Chapter 24), self-supervised teachers such as BYOL's and DINO's (Chapter 25), and many vision and language models. The reason is that stochastic gradient descent with a constant step does not converge to the minimum but fluctuates around it, and averaging removes much of the fluctuation without lowering the step. Uniform averaging of the iterates (Polyak and Juditsky, 1992) attains the optimal asymptotic variance for stochastic approximation; the exponential average is a moving window of effective length $1/(1-\beta)$ that can follow a slowly moving optimum.

**How much variance is removed.** Near a minimum with curvature $h$, SGD with step $\eta$ on one coordinate is the autoregression $x_{t+1}=ax_t+\eta\xi_t$ with $a=1-\eta h$ and gradient noise $\xi_t$ of variance $\sigma^2$, whose stationary variance is $\eta^2\sigma^2/(1-a^2)$ and whose autocorrelation at lag $k$ is $a^{\lvert k\rvert}$. The average $\bar x_t=(1-\beta)\sum_i\beta^ix_{t-i}$ has variance $(1-\beta)^2\sum_{i,j}\beta^{i+j}a^{\lvert i-j\rvert}\mathrm{Var}(x)$, and summing the double geometric series gives

```math
\frac{\mathrm{Var}(\bar x)}{\mathrm{Var}(x)}=\frac{(1-\beta)(1+a\beta)}{(1+\beta)(1-a\beta)} .
```

For uncorrelated iterates ($a=0$) this is $(1-\beta)/(1+\beta)$, about $1/200$ for $\beta=0.99$. Correlated iterates gain less, because consecutive iterates carry overlapping information: as $a\to1$ the ratio tends to one, and averaging helps only when the window $1/(1-\beta)$ is long compared with the iterates' correlation time $1/(1-a)$.

**Why the average can be worse.** The average lags the iterates by about $\beta/(1-\beta)$ steps, 99 steps for $\beta=0.99$, so while the weights are still moving it describes the model of a hundred steps ago. Initialising the average at zero and dividing by $1-\beta^t$, the same bias correction as Adam's, removes the influence of the initial value; warming up $\beta$ (for example $`\beta_t=\min(\beta,(1+t)/(10+t))`$) or starting the average later does the same. Two implementation details are common bugs. Buffers that are not parameters, such as batch-normalisation running statistics, must be averaged too or recomputed for the averaged weights, because statistics collected with the raw weights do not match the averaged network. And the average must be kept in FP32: with $\beta=0.9999$ the update $(1-\beta)(\theta_t-\bar\theta_{t-1})$ is far below the resolution of BF16 weights and would be lost to rounding (Chapter 40). Karras et al. (CVPR 2024) go further and store periodic snapshots so that the averaging profile can be chosen after training.

The laboratory simulates SGD on a quadratic with $a=0.9$ and averages with $\beta=0.99$: over 400,000 steps the variance ratio is 0.0889 against the predicted 0.0872 (the difference is the sampling error of a variance estimated from correlated samples). Started from $x_0=10$, at step 100 the raw iterate is $-0.287$, an average initialised at $x_0$ is still at 3.545, and the zero-initialised, bias-corrected average is at 0.446: better, but still behind the raw iterate, which is why averaged models are compared with raw ones before being trusted early in training.

```python
# An exponential moving average of the weights reduces stationary noise by a predictable factor.
em_r = np.random.default_rng(1494)
em_h, em_eta, em_sig, em_beta = 1.0, 0.1, 1.0, 0.99
em_a = 1 - em_eta * em_h
em_T = 400_000; em_x = np.empty(em_T); x_ = 0.0
em_noise = em_r.normal(size=em_T)
for t in range(em_T):
    x_ = em_a * x_ + em_eta * em_sig * em_noise[t]; em_x[t] = x_
from scipy.signal import lfilter
em_e = lfilter([1 - em_beta], [1, -em_beta], em_x)            # e_t = beta e_{t-1} + (1 - beta) x_t
em_ratio = em_e[10000:].var() / em_x[10000:].var()
em_pred = (1 - em_beta) * (1 + em_a * em_beta) / ((1 + em_beta) * (1 - em_a * em_beta))
assert abs(em_ratio / em_pred - 1) < 0.05
# early in training the average lags: start far from the optimum
em_x2 = np.empty(300); x_ = 10.0
for t in range(300):
    x_ = em_a * x_ + em_eta * em_sig * em_noise[t]; em_x2[t] = x_
em_raw = lfilter([1 - em_beta], [1, -em_beta], em_x2, zi=[em_beta * em_x2[0]])[0]   # EMA initialised at the first iterate
em_corr = lfilter([1 - em_beta], [1, -em_beta], em_x2) / (1 - em_beta ** np.arange(1, 301))   # zero-initialised, bias-corrected
assert abs(em_raw[99]) > 5 * abs(em_x2[99]) and abs(em_corr[99]) < abs(em_raw[99])
print("EMA (beta=%.2f) of SGD iterates with a=%.2f: variance ratio %.4f, predicted %.4f; at step 100 from x0=10: raw iterate %.3f, "
      "EMA %.3f, bias-corrected zero-initialised EMA %.3f" % (em_beta, em_a, em_ratio, em_pred, em_x2[99], em_raw[99], em_corr[99]))
```

## Mixed precision and loss scaling

**Formats.** FP32 has 8 exponent and 23 mantissa bits; FP16 has 5 and 10, so its smallest normal number is $2^{-14}\approx6.1\times10^{-5}$ (subnormals reach $2^{-24}\approx6\times10^{-8}$) and its largest is 65,504; BF16 keeps FP32's 8 exponent bits with 7 mantissa bits, so it has FP32's range with less precision (Chapter 6). Mixed-precision training computes matrix products in FP16 or BF16, keeps an FP32 master copy of the weights (small updates added to large weights would otherwise be lost to rounding) and accumulates reductions in FP32.

**Loss scaling.** Multiplying the loss by a positive factor $S$ multiplies the gradients by $S$. On hardware doing some backward computations in FP16, scaling can keep small gradients from rounding to zero. After backpropagation, check the scaled gradients for infinities or invalid numbers. If they are finite, convert them to the optimiser's working precision and divide them by the factor used for that backward pass. Compute gradient clipping, if needed, on those unscaled gradients. An optimiser that instead clips the scaled values changes the effective clipping threshold from $C$ to $C/S$, where $C$ is the intended norm limit.

A dynamic scaler lowers $S$ and skips the optimiser step when overflow occurs. After several successful steps it may raise $S$ for the next backward pass. The current gradients still belong to the old factor. Keep one factor for all microbatches whose gradients are accumulated into a single update. BF16 uses the same number of exponent bits as FP32, so underflow is usually less of a concern. The lab separates the representable range of each format from the bookkeeping needed to apply an update. [Micikevicius et al., Mixed Precision Training, Section 3](https://arxiv.org/abs/1710.03740)

```python
grads32 = np.exp(rng.uniform(np.log(1e-10), np.log(1e-2), 100_000)).astype(np.float32)
lost_unscaled = np.mean(grads32.astype(np.float16) == 0)
S = 2.0 ** 16
recovered = (grads32 * S).astype(np.float16).astype(np.float32) / S
lost_scaled = np.mean(recovered == 0)
rel_err = np.median(np.abs(recovered - grads32) / grads32)
assert lost_unscaled > 0.15 and lost_scaled == 0 and rel_err < 1e-3
with np.errstate(over="ignore"): assert np.isinf(np.float16(70000.0)) and np.float32(np.float16(1 + 2 ** -11)) == 1.0     # range and precision limits
# BF16 has FP32 range: the smallest gradient survives without scaling (precision ~ 3 significant digits)
bf = torch.tensor(grads32).to(torch.bfloat16).float().numpy()
assert np.mean(bf == 0) == 0 and np.median(np.abs(bf - grads32) / grads32) < 5e-3

class DynamicScaler:
    def __init__(self, scale=2.0 ** 16, growth_interval=3): self.s, self.good, self.k = scale, 0, growth_interval
    def step(self, scaled_grads):
        if not np.all(np.isfinite(scaled_grads)):
            self.s /= 2; self.good = 0; return None                # skip the update
        unscaled = scaled_grads.astype(np.float32) / self.s
        self.good += 1
        if self.good == self.k:
            self.s *= 2
            self.good = 0
        return unscaled
sc = DynamicScaler(2.0 ** 20)
assert sc.step(np.array([np.inf])) is None
step_scale = sc.s
for _ in range(3):
    assert np.array_equal(sc.step(np.array([step_scale])), np.array([1.0]))
assert sc.s == 2.0 ** 20
print("FP16 underflow without scaling: %.1f%%, with scaling: %.1f%%" % (100 * lost_unscaled, 100 * lost_scaled))
```


### Interview follow-up on loss scaling and clipping

A backward pass uses scale $S=8$ and returns scaled gradients $[24,32]$. To limit unusually large updates, the optimiser clips the Euclidean gradient norm at $2$. This step qualifies for doubling the scale. Find the gradient the optimiser should receive and the scale for the next backward pass.

First divide by the backward pass's scale to obtain $[3,4]$. Its Euclidean norm is $\sqrt{3^2+4^2}=5$. Multiplying both components by $2/5$ preserves the direction and lowers the norm to two. The optimiser receives $[1.2,1.6]$, and the next backward pass uses $16$. If you clip before unscaling, the norm $40$ is cut to $2$ and then divided by $8$, so the gradient reaches the optimiser with norm $0.25$. The difference persists when every value is finite. Test the order on a step that actually hits the clipping threshold and test scale growth on a step that does not hit it, because clipping can hide an error in the scale.

```python
import math

used_scale = 8.0
scaled_gradient = (24.0, 32.0)
limit = 2.0
unscaled = tuple(value / used_scale for value in scaled_gradient)
clip_factor = min(1.0, limit / math.hypot(*unscaled))
update = tuple(value * clip_factor for value in unscaled)
assert all(math.isclose(actual, expected) for actual, expected in zip(update, (1.2, 1.6)))
assert math.isclose(math.hypot(*update), limit)
assert math.isclose(limit / used_scale, 0.25)
```

## Activation checkpointing

An activation is an intermediate output passed from one layer to the next. In an ordinary training pass, the backward calculation retrieves saved activations to compute derivatives. If a chain has $L$ equal-size layers, storing all these tensors takes memory proportional to $L$. **Activation checkpointing** keeps some intermediate tensors and recomputes the parts of the forward pass between them. Here a checkpoint is a saved activation in GPU or host memory during a step. It serves a different purpose from saving a model and optimiser to disk for recovery.

Save the input and then a boundary every $k$ layers. There are roughly $L/k$ boundary tensors. To backpropagate through one segment, start from its saved boundary, redo its forward operations and hold the at most $k$ activations from that segment. Free those once the backward pass moves to the preceding segment. Peak activation storage is on the order of $L/k+k$ tensors. If $k$ is treated as continuous, the derivative of this expression is $1-L/k^2$, which vanishes at $k=\sqrt L$. For a concrete 36-layer chain, six-layer segments balance six boundaries against six temporary activations, plus endpoint bookkeeping. This count leaves out parameters, optimiser state and workspaces, which checkpointing may leave untouched.

Each segment's forward calculation is repeated once. If the original forward pass costs $F$ and backward costs about $2F$, the total rises from $3F$ to about $4F$. The result depends on the network and on which tensors are saved. Recompute stochastic operations such as dropout with the same random choices if you want the same gradient. The lab checks both the saved-activation count and the input gradient against the version that saves every layer.

```python
def chain_forward_backward(Ws, x, gout, checkpoint_every=None):
    """Tanh MLP chain. Returns input gradient and the peak number of stored layer activations."""
    L = len(Ws); stored = {0: x}; peak = 1
    h = x
    for i, W in enumerate(Ws):
        h = np.tanh(h @ W)
        if checkpoint_every is None or (i + 1) % checkpoint_every == 0: stored[i + 1] = h
        peak = max(peak, len(stored))
    g = gout
    i = L
    while i > 0:
        start = max(k for k in stored if k < i) if checkpoint_every else i - 1
        seg = {start: stored[start]}                      # recompute the segment from its checkpoint
        for j in range(start, i): seg[j + 1] = np.tanh(seg[j] @ Ws[j])
        peak = max(peak, len(stored) + len(seg))
        for j in range(i - 1, start - 1, -1):
            g = (g * (1 - seg[j + 1] ** 2)) @ Ws[j].T
        i = start
    return g, peak

Ws = [rng.normal(0, 0.3, (16, 16)) for _ in range(36)]
x = rng.normal(size=(4, 16)); go = rng.normal(size=(4, 16))
g_full, peak_full = chain_forward_backward(Ws, x, go)
g_ck, peak_ck = chain_forward_backward(Ws, x, go, checkpoint_every=6)
xt = torch.tensor(x, requires_grad=True); h = xt
for W in Ws: h = torch.tanh(h @ torch.tensor(W))
h.backward(torch.tensor(go))
assert close(g_full, xt.grad) and close(g_ck, xt.grad)
assert peak_full >= 37 and peak_ck <= 6 + 1 + 7
print("checkpointing ok: peak stored activations %d -> %d" % (peak_full, peak_ck))
```

## Autoregressive decoding with a key–value cache

A decoder generates tokens one at a time. At each layer, attention turns the new token's representation into a query, key and value. The query scores keys up to the current position. Those scores determine how much of each value contributes to the result. With a causal mask, earlier tokens cannot see the new one, so their keys and values stay valid as the prefix grows. Keep them in memory. At step $t$, compute the new query, key and value and append the last two to the cache. The query still scores $t$ keys in ordinary dense attention. Caching avoids repeating old projections but does not remove that scan.

Count one key and one value for every layer, token and key–value head. Each head stores a vector of length $d_{\text{head}}$. For 80 layers, 8 key–value heads of dimension 128 and two bytes per BF16 number, one token takes $2\times80\times8\times128\times2=327{,}680$ bytes. A batch of 32 sequences of 8,000 tokens holds $32\times8{,}000=256{,}000$ token positions. Multiplying gives $83{,}886{,}080{,}000$ bytes, about 83.9 decimal GB, before allocation overhead or model weights. Sharing a key–value head among several query heads saves memory because the shared vectors only need to be stored once. Allocating cache space in fixed-size blocks lets a serving system grow each sequence's allocation as tokens arrive. The demonstration uses concatenation for clarity, which copies older cache entries. A serving implementation can avoid that copy by writing to preallocated slots or blocks. The test compares cached and full-prefix logits within a floating-point tolerance.

```python
class TinyDecoder:
    def __init__(self, vocab=11, d=16, heads=2, seed=0):
        r = np.random.default_rng(seed); s = 1 / math.sqrt(d)
        self.E = r.normal(0, 1, (vocab, d)); self.Wq, self.Wk, self.Wv, self.Wo = (r.normal(0, s, (d, d)) for _ in range(4))
        self.Wout = r.normal(0, s, (d, vocab)); self.h, self.d = heads, d
    def _split(self, x): return x.reshape(len(x), self.h, -1).transpose(1, 0, 2)          # (heads, T, dh)
    def full(self, tokens):
        x = self.E[tokens]; q, k, v = (self._split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        att = q @ k.transpose(0, 2, 1) / math.sqrt(q.shape[-1])
        att = att + np.triu(np.full(att.shape[-2:], -np.inf), 1)
        att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
        o = (att @ v).transpose(1, 0, 2).reshape(len(tokens), -1)
        return (x + o @ self.Wo) @ self.Wout
    def step(self, token, cache):
        x = self.E[[token]]; q, k, v = (self._split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        cache["k"] = k if cache.get("k") is None else np.concatenate([cache["k"], k], 1)
        cache["v"] = v if cache.get("v") is None else np.concatenate([cache["v"], v], 1)
        att = q @ cache["k"].transpose(0, 2, 1) / math.sqrt(q.shape[-1])     # no mask needed: only the past is cached
        att = np.exp(att - att.max(-1, keepdims=True)); att /= att.sum(-1, keepdims=True)
        o = (att @ cache["v"]).transpose(1, 0, 2).reshape(1, -1)
        return ((x + o @ self.Wo) @ self.Wout)[0]

dec = TinyDecoder(); seq = [1]; cache = {}
cached_logits = []
for _ in range(12):
    logits = dec.step(seq[-1], cache); cached_logits.append(logits); seq.append(int(np.argmax(logits)))
full_logits = dec.full(seq[:-1])
assert close(np.array(cached_logits), full_logits, 1e-10)
kv_bytes = 2 * 80 * 8 * 128 * 2
assert kv_bytes == 327_680 and abs(kv_bytes * 32 * 8000 / 1e9 - 83.9) < 0.1
print("KV-cache decoding matches full recomputation; cache %.2f MB per token for the example model" % (kv_bytes / 1e6))
```

## Knowledge distillation

A student learns from a teacher's softened output distribution: with temperature $T$, $p_i^{(T)}=\mathrm{softmax}(z_i/T)$. The distillation loss is $`T^2\thinspace\mathrm{KL}(p^{(T)}_{\text{teacher}}\thinspace\Vert\thinspace p^{(T)}_{\text{student}})`$, usually mixed with the ordinary cross-entropy on hard labels. The soft targets carry "dark knowledge": the relative probabilities of wrong classes (a 3 resembles an 8 more than a 7) are information that one-hot labels lack. The factor $T^2$ keeps the gradient scale independent of $T$: the gradient of the KL term with respect to a student logit is $\frac1T(p_s^{(T)}-p_t^{(T)})$, and for large $T$ the probability differences themselves scale as $1/T$, so the gradient shrinks as $1/T^2$ without the correction. In the high-temperature limit with zero-mean logits, distillation reduces to matching logits by squared error. For language models, distillation is applied per token on the teacher's distribution over the vocabulary, or by training on the teacher's sampled outputs (sequence-level distillation); on-policy variants train on the student's own samples scored by the teacher, which reduces the train–test mismatch (Chapter 45).

```python
def distill_loss_grad(zs, zt, T):
    def sm(z): e = np.exp(z / T - (z / T).max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
    ps, pt = sm(zs), sm(zt)
    loss = T * T * np.mean(np.sum(pt * (np.log(pt) - np.log(ps)), 1))
    grad = T * (ps - pt) / len(zs)                               # T^2 * (1/T) * (ps - pt), averaged
    return loss, grad

zs, zt = rng.normal(size=(8, 6)), rng.normal(size=(8, 6)) * 2
for T in (1.0, 4.0):
    l, g = distill_loss_grad(zs, zt, T)
    zst = torch.tensor(zs, requires_grad=True)
    lt = T * T * F.kl_div(F.log_softmax(zst / T, 1), F.softmax(torch.tensor(zt) / T, 1), reduction="batchmean")
    lt.backward()
    assert close(l, lt.item()) and close(g, zst.grad)
# with the T^2 factor, the gradient magnitude stays roughly constant as T grows
gn = [np.abs(distill_loss_grad(zs, zt, T)[1]).mean() for T in (2.0, 8.0, 32.0)]
assert max(gn) / min(gn) < 1.5
print("distillation ok; mean |grad| at T=2,8,32:", np.round(gn, 4))
```

## Pruning

**Unstructured magnitude pruning** sets the weights of smallest absolute value to zero, globally or per layer, usually followed by fine-tuning; iterating prune–retrain reaches high sparsity with little accuracy loss, but unstructured sparsity speeds up inference only with sparse kernels at high sparsity. **Structured pruning** removes whole channels, heads or layers, which shrinks the dense computation directly. **2:4 semi-structured sparsity** keeps the two largest of every four consecutive weights; NVIDIA tensor cores from the Ampere generation execute it at up to twice the dense throughput for matrix multiplication. The **lottery ticket hypothesis** observed that dense networks contain sparse subnetworks that, reset to their original initialisation and trained alone, match the dense accuracy; for large networks the result holds when rewinding to weights from early in training rather than to initialisation (Chapter 45). The laboratory checks the masks and measures how much of the output a 2:4 mask preserves compared with a random 50 percent mask.

```python
def magnitude_mask(W, sparsity):
    k = int(round(sparsity * W.size)); thr = np.partition(np.abs(W).ravel(), k - 1)[k - 1]
    return np.abs(W) > thr

def two_four_mask(W):
    groups = np.abs(W).reshape(-1, 4); keep = np.argsort(groups, 1)[:, 2:]
    mask = np.zeros_like(groups, dtype=bool); np.put_along_axis(mask, keep, True, 1)
    return mask.reshape(W.shape)

W = rng.normal(size=(64, 64)); Xin = rng.normal(size=(256, 64))
m_mag = magnitude_mask(W, 0.5); m24 = two_four_mask(W)
assert abs(m_mag.mean() - 0.5) < 1e-9 and m24.reshape(-1, 4).sum(1).tolist() == [2] * (W.size // 4)
rand = rng.random(W.shape) < 0.5
err = lambda m: np.linalg.norm(Xin @ (W * m) - Xin @ W) / np.linalg.norm(Xin @ W)
assert err(m_mag) < err(m24) < err(rand)
print("relative output error at 50%% sparsity: magnitude %.3f, 2:4 %.3f, random %.3f" % (err(m_mag), err(m24), err(rand)))
```

## Quantisation

**Uniform quantisation** maps a real value $x$ to an integer $q=\mathrm{clamp}(\mathrm{round}(x/s)+z,q_{\min},q_{\max})$ and back as $\hat x=s(q-z)$. **Symmetric** quantisation ($z=0$, $s=\max\lvert x\rvert/127$ for int8) suits weights centred on zero; **asymmetric** quantisation chooses $s=(x_{\max}-x_{\min})/255$ and a zero point $z$ so that the range is used fully, which suits non-negative activations after ReLU. The rounding error is at most $s/2$ per value, so a single outlier that inflates $\max\lvert x\rvert$ degrades every other value. Hence the standard refinements: **per-channel** scales for weights (one scale per output channel), **per-group** scales of 64 to 128 values for 4-bit weights, and outlier handling for activations (LLM.int8 keeps outlier feature dimensions in higher precision; SmoothQuant migrates activation scale into the weights). **Post-training quantisation** calibrates scales on sample data; **GPTQ** quantises weights column by column and updates the remaining weights to compensate the error using second-order information (implemented in Chapter 45); **AWQ** protects the weights that multiply large activations; **quantisation-aware training** simulates quantisation in the forward pass and passes gradients straight through the rounding. Weight-only 4-bit quantisation speeds up memory-bound decoding by reducing the bytes read per token; int8 or FP8 activation and weight quantisation speeds up compute-bound prefill on hardware with integer or FP8 tensor cores.

```python
def quant_sym(x, bits=8, axis=None):
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(x).max(axis=axis, keepdims=axis is not None) / qmax
    q = np.clip(np.round(x / s), -qmax - 1, qmax)
    return q * s

def quant_asym(x, bits=8):
    lo, hi = x.min(), x.max(); s = (hi - lo) / (2 ** bits - 1); z = np.round(-lo / s)
    q = np.clip(np.round(x / s) + z, 0, 2 ** bits - 1)
    return (q - z) * s

Wq = rng.normal(0, 0.02, (128, 256)) * rng.uniform(0.2, 5, (128, 1))     # output channels with different scales
per_tensor = np.abs(quant_sym(Wq) - Wq).mean(); per_channel = np.abs(quant_sym(Wq, axis=1) - Wq).mean()
assert per_channel < per_tensor / 2
act = np.maximum(rng.normal(1, 1, 10_000), 0)                              # non-negative activations
assert np.abs(quant_asym(act) - act).mean() < np.abs(quant_sym(act) - act).mean()
w = rng.normal(size=4096); w_out = w.copy(); w_out[0] = 50.0                # one outlier
e_clean = np.abs(quant_sym(w, 4) - w)[1:].mean(); e_outlier = np.abs(quant_sym(w_out, 4) - w_out)[1:].mean()
assert e_outlier > 5 * e_clean
s = np.abs(w).max() / 127; assert np.abs(quant_sym(w) - w).max() <= s / 2 + 1e-12
print("int8 mean abs error: per-tensor %.2e, per-channel %.2e; 4-bit error x%.0f with one outlier" % (per_tensor, per_channel, e_outlier / e_clean))
```

## Word embeddings with skip-gram and negative sampling

Word2vec's skip-gram model predicts context words from a centre word. With centre vector $u_c$ and context vector $v_o$, negative sampling replaces the full softmax over the vocabulary by a binary task: score the true pair high and $k$ sampled noise words low, $\ell=-\log\sigma(u_c^\top v_o)-\sum_{j=1}^k\log\sigma(-u_c^\top v_{n_j})$, with noise words drawn from the unigram distribution raised to the power $3/4$. The gradients are $\partial\ell/\partial u_c=(\sigma(u_c^\top v_o)-1)v_o+\sum_j\sigma(u_c^\top v_{n_j})v_{n_j}$, and similarly for the context vectors. Levy and Goldberg showed that the optimum factorises a shifted pointwise mutual-information matrix, which connects word2vec to classical count-based methods. The same loss, with users and items instead of words, is the basis of many retrieval models (Chapters 73 and 82). The laboratory trains on a synthetic corpus with two topics and checks that words of the same topic end up closer than words of different topics.

```python
def train_sgns(corpus, V, d=16, window=2, k=5, lr=0.05, epochs=30, seed=0):
    r = np.random.default_rng(seed)
    U = r.normal(0, 0.1, (V, d)); C = np.zeros((V, d))
    counts = np.bincount(corpus, minlength=V) ** 0.75; noise = counts / counts.sum()
    sig = lambda x: 1 / (1 + np.exp(-x))
    for _ in range(epochs):
        for i, w in enumerate(corpus):
            for j in range(max(0, i - window), min(len(corpus), i + window + 1)):
                if j == i: continue
                o = corpus[j]; neg = r.choice(V, k, p=noise)
                ctx = np.r_[o, neg]; labels = np.r_[1.0, np.zeros(k)]
                s = sig(C[ctx] @ U[w]); err = s - labels                 # gradient of the loss wrt scores
                gU = err @ C[ctx]; C[ctx] -= lr * np.outer(err, U[w]); U[w] -= lr * gU
    return U

topic_a, topic_b = list(range(0, 10)), list(range(10, 20))
r2 = np.random.default_rng(1)
corpus = np.concatenate([r2.choice(topic_a if t % 2 == 0 else topic_b, 12) for t in range(120)])
Uw = train_sgns(corpus, 20)
Un = Uw / np.linalg.norm(Uw, axis=1, keepdims=True); S = Un @ Un.T
within = np.mean([S[i, j] for i in topic_a for j in topic_a if i != j] + [S[i, j] for i in topic_b for j in topic_b if i != j])
across = np.mean([S[i, j] for i in topic_a for j in topic_b])
assert within > across + 0.3
print("word2vec ok: mean cosine within topics %.2f, across topics %.2f" % (within, across))
```

### What skip-gram with negative sampling converges to

The claim that word2vec factorises a PMI matrix (Levy and Goldberg, 2014) has a short derivation that interviewers expect. Let $n_{wc}$ count the occurrences of context $c$ in the window of word $w$, $n_w=\sum_cn_{wc}$ and $n_c=\sum_wn_{wc}$ the marginal counts and $\lvert D\rvert$ the number of pairs, and let negative contexts be drawn from $P_n(c)=n_c/\lvert D\rvert$. Summed over the corpus, the expected objective (to be maximised) is $\sum_{w,c}\big[n_{wc}\log\sigma(x_{wc})+kn_wP_n(c)\log\sigma(-x_{wc})\big]$ with $x_{wc}=u_w^\top v_c$. If the dimension is large enough for every $x_{wc}$ to be set independently, each term can be maximised separately. Using $\frac{d}{dx}\log\sigma(x)=1-\sigma(x)$ and $\frac{d}{dx}\log\sigma(-x)=-\sigma(x)$, the derivative vanishes when $n_{wc}(1-\sigma(x))=kn_wP_n(c)\sigma(x)$, that is $e^x=n_{wc}/(kn_wP_n(c))$, so

```math
u_w^\top v_c=\log\frac{n_{wc}\lvert D\rvert}{n_wn_c}-\log k=\mathrm{PMI}(w,c)-\log k .
```

With the smoothed noise distribution $P_n(c)\propto n_c^{3/4}$ used in practice, the same argument gives a PMI computed with the smoothed context distribution, which raises the scores of rare contexts less than plain PMI does. Pairs never observed have $\mathrm{PMI}=-\infty$, so their dot products are pushed down without limit when the dimension allows it. When the dimension is smaller than the vocabulary, the dot products cannot match every entry, and the objective becomes a weighted low-rank factorisation of the shifted PMI matrix in which frequent pairs, which contribute more terms, are fitted better. This connects word2vec to the count-based methods it replaced and explains why its embeddings behave like the leading factors of a PMI matrix. The same loss with users and items in place of words is the basis of many retrieval models (Chapters 73 and 82).

The laboratory counts co-occurrences in a window of two over 200,000 tokens of a Markov chain with 8 states, so that every pair occurs, and maximises the expected objective with $k=5$ and full-rank embeddings ($d=V=8$) by L-BFGS. The dot products match $\mathrm{PMI}-\log k$ to $2.8\times10^{-6}$ for all 64 pairs, with PMI values between $-0.83$ and $0.75$.

```python
# Skip-gram with negative sampling converges to shifted PMI when the embedding is full rank.
pm_r = np.random.default_rng(1495); pm_V, pm_k = 8, 5
pm_P = pm_r.dirichlet(np.ones(pm_V) * 2, size=pm_V)                         # a Markov chain with dense transitions
pm_seq = [0]
for _ in range(200_000): pm_seq.append(pm_r.choice(pm_V, p=pm_P[pm_seq[-1]]))
pm_seq = np.array(pm_seq); pm_N = np.zeros((pm_V, pm_V))
for off in (1, 2):                                                            # window 2, both directions
    np.add.at(pm_N, (pm_seq[:-off], pm_seq[off:]), 1); np.add.at(pm_N, (pm_seq[off:], pm_seq[:-off]), 1)
pm_D = pm_N.sum(); pm_w, pm_c = pm_N.sum(1), pm_N.sum(0)
pm_shift_pmi = np.log(pm_N * pm_D / np.outer(pm_w, pm_c)) - math.log(pm_k)    # unigram noise: PMI - log k
pm_g = torch.Generator().manual_seed(1495)
pm_U = (0.1 * torch.randn(pm_V, pm_V, generator=pm_g)).requires_grad_(); pm_C = (0.1 * torch.randn(pm_V, pm_V, generator=pm_g)).requires_grad_()
pm_pos = torch.tensor(pm_N / pm_D); pm_neg = torch.tensor(pm_k * np.outer(pm_w, pm_c) / pm_D ** 2)   # expected positive and negative pair frequencies
pm_opt = torch.optim.LBFGS([pm_U, pm_C], lr=1, max_iter=2000, tolerance_grad=1e-12, tolerance_change=1e-15,
                           history_size=50, line_search_fn="strong_wolfe")
def pm_closure():                                                            # minus the expected SGNS objective
    pm_opt.zero_grad(); S = pm_U @ pm_C.T
    loss = -(pm_pos * F.logsigmoid(S) + pm_neg * F.logsigmoid(-S)).sum(); loss.backward(); return loss
pm_opt.step(pm_closure)
pm_dot = (pm_U @ pm_C.T).detach().numpy()
assert np.abs(pm_dot - pm_shift_pmi).max() < 1e-4
print("SGNS with d = V = %d: max |u_w . v_c - (PMI - log k)| = %.1e over all %d pairs (PMI range %.2f to %.2f)"
      % (pm_V, np.abs(pm_dot - pm_shift_pmi).max(), pm_V * pm_V, pm_shift_pmi.min() + math.log(pm_k), pm_shift_pmi.max() + math.log(pm_k)))
```

## Data processing for training

Most of a training pipeline is data handling, and interviews probe it: **padding and masking** (pad variable-length sequences to a batch maximum and mask padded positions out of attention and the loss, or the model learns from padding); **bucketing** (grouping sequences of similar length into batches), which reduces wasted computation; **sequence packing** (concatenating short documents into full-length rows with attention masks that stop attention across document boundaries); **normalisation statistics** computed on the training split only; **shuffling** at the level that removes order effects without leaking (by user or session for grouped data); **deduplication** of training data and of train–test overlap; and **augmentation** applied to training data only. The test measures the padding waste of random batching versus length bucketing, and checks that a masked mean loss ignores padded positions.

```python
lengths = rng.integers(5, 500, 4096)
def padding_waste(order, batch=32):
    waste = total = 0
    for b in range(0, len(order), batch):
        L = lengths[order[b:b + batch]]; waste += (L.max() - L).sum(); total += L.max() * len(L)
    return waste / total
random_waste = padding_waste(rng.permutation(len(lengths)))
bucketed = np.argsort(lengths); chunks = [bucketed[i:i + 32] for i in range(0, len(bucketed), 32)]
rng.shuffle(chunks); bucket_waste = padding_waste(np.concatenate(chunks))          # shuffle batches, not items
assert random_waste > 0.3 and bucket_waste < 0.02

tok_loss = rng.random((3, 6)); mask = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0]], bool)
masked_mean = (tok_loss * mask).sum() / mask.sum()
assert close(masked_mean, tok_loss[mask].mean())
naive = tok_loss.mean()                                                              # wrong: averages padding too
print("padding waste: random %.1f%%, bucketed %.2f%%; masked loss %.3f vs naive %.3f" % (100 * random_waste, 100 * bucket_waste, masked_mean, naive))
```

### Sequence packing without cross-contamination

Bucketing reduces padding but still wastes some, and it changes the length distribution within a batch. *Packing* concatenates several short documents into one row of the full context length, so that no position is wasted. It is a correct implementation of training on the separate documents only if three things are done, and each corresponds to a bug that interviewers ask about. First, the attention mask must be block-diagonal as well as causal: token $i$ may attend to token $j$ only if $j\le i$ and both belong to the same document; with the causal mask alone, later documents attend to earlier ones (Krell et al., 2021, call this cross-contamination). Second, positions must be those of each token within its own document. With absolute position embeddings this means resetting the position index at each document boundary; with rotary embeddings (RoPE) the attention score depends only on the difference of positions, $\langle R_mq,R_nk\rangle=\langle q,R_{n-m}k\rangle$ (Chapter 17), and differences within a document are the same whatever the offset, so the block-diagonal mask alone already makes packed and separate attention identical. Third, the loss must not ask the last token of one document to predict the first token of the next; that label position is masked, or an end-of-document token is the target. The normalisation of the loss then follows the rules of Chapter 60: a token-level mean over a packed row weights long documents more than a per-document mean does.

Efficient kernels never form the $T\times T$ block mask. Variable-length attention kernels take the cumulative document boundaries in the row (often called `cu_seqlens`, here $[0,5,12,16]$ for documents of lengths 5, 7 and 4) and compute each block separately. Pretraining pipelines differ in whether they allow attention to cross document boundaries separated only by an end-of-text token; fine-tuning on packed examples, where documents are unrelated conversations, must mask.

The laboratory packs three documents into a row of 16 tokens and compares one attention layer applied to the packed row with the same layer applied to each document separately. With absolute positions, the block-diagonal mask with reset positions reproduces the separate outputs to $6\times10^{-16}$; the block mask without the reset differs by 2.1; and the causal mask alone differs by 2.4. With RoPE, the block mask matches to $10^{-15}$ with or without resetting the positions, and the causal mask alone differs by 1.9.

```python
# Packed sequences need a block-diagonal causal mask, and absolute positions need resetting.
pk_r = np.random.default_rng(1496); pk_d, pk_V = 16, 20
pk_E = pk_r.normal(size=(pk_V, pk_d)); pk_Pabs = pk_r.normal(0, 0.5, (64, pk_d))
pk_Wq, pk_Wk, pk_Wv = (pk_r.normal(0, 1 / math.sqrt(pk_d), (pk_d, pk_d)) for _ in range(3))
def pk_rope(x, pos):
    half = x.shape[-1] // 2; f = 1.0 / 10000 ** (np.arange(half) / half); ang = pos[:, None] * f[None]
    c, s = np.cos(ang), np.sin(ang); x1, x2 = x[:, :half], x[:, half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], 1)
def pk_attend(tokens, pos, mask, kind):
    x = pk_E[tokens] + (pk_Pabs[pos] if kind == "absolute" else 0)
    q, k, v = x @ pk_Wq, x @ pk_Wk, x @ pk_Wv
    if kind == "rope": q, k = pk_rope(q, pos), pk_rope(k, pos)
    s = q @ k.T / math.sqrt(pk_d) + np.where(mask, 0.0, -np.inf)
    s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True); return s @ v
pk_docs = [pk_r.integers(0, pk_V, n) for n in (5, 7, 4)]
pk_tok = np.concatenate(pk_docs); pk_doc_id = np.repeat(np.arange(3), [5, 7, 4]); pk_T = len(pk_tok)
pk_causal = np.tril(np.ones((pk_T, pk_T), bool)); pk_block = pk_causal & (pk_doc_id[:, None] == pk_doc_id[None])
pk_reset = np.concatenate([np.arange(len(d)) for d in pk_docs]); pk_global = np.arange(pk_T)
pk_res = {}
for kind in ("absolute", "rope"):
    sep = np.concatenate([pk_attend(d, np.arange(len(d)), np.tril(np.ones((len(d), len(d)), bool)), kind) for d in pk_docs])
    pk_res[kind] = {name: np.abs(pk_attend(pk_tok, pos, m, kind) - sep).max()
                    for name, pos, m in [("block+reset", pk_reset, pk_block), ("block only", pk_global, pk_block),
                                         ("causal only", pk_reset, pk_causal)]}
assert pk_res["absolute"]["block+reset"] < 1e-12 and pk_res["absolute"]["block only"] > 1e-3
assert pk_res["rope"]["block+reset"] < 1e-12 and pk_res["rope"]["block only"] < 1e-12 and pk_res["rope"]["causal only"] > 1e-3
pk_cu = np.r_[0, np.cumsum([len(d) for d in pk_docs])]                            # cu_seqlens for variable-length kernels
print("packing, max |packed - separate|: absolute positions %s; RoPE %s; cu_seqlens %s"
      % ({k_: "%.1e" % v_ for k_, v_ in pk_res["absolute"].items()}, {k_: "%.1e" % v_ for k_, v_ in pk_res["rope"].items()}, pk_cu.tolist()))
```

## Cost and memory of the components

The components of this chapter have memory costs that can be written down in advance, and an implementation round often includes "how much memory does this need, and where does it go?". For a model with $P$ parameters, mixed-precision training with Adam stores 16 bytes per parameter (BF16 weights and gradients, FP32 master weights and two moments; Chapter 40), and an EMA of the weights adds 4 more. Activations dominate otherwise and are derived term by term for a Transformer layer in Chapter 40; checkpointing trades them for recomputation as derived above. A key–value cache costs $2\times\text{layers}\times\text{kv heads}\times d_{\text{head}}\times\text{bytes}$ per token. Normalisation layers save one or two scalars per row. Two terms are easy to forget. Attention probabilities, if materialised, cost $B\times h\times T^2$ numbers per layer, which is why FlashAttention recomputes them (Chapter 39). And the logits of the output layer cost $B\times T\times V$ numbers, as large as many layers together for large vocabularies: 16.8 GB in FP32 for 8 sequences of 4,096 tokens and a vocabulary of 128,000, before the gradient of the same size.

The loss is a sum over tokens, so it can be computed in chunks of tokens: each chunk forms its logits, computes its loss and the gradients with respect to its hidden states and to the output matrix, and discards the logits. Only one chunk of logits exists at a time, and the result is exact, not an approximation. Fused "chunked cross-entropy" kernels do the same inside one kernel; vocabulary-parallel training splits the other axis (Chapter 42). The laboratory checks that the chunked loss and both gradients equal the full computation to $10^{-10}$ relative.

```python
# Cross-entropy over a large vocabulary in chunks of tokens gives the same loss and gradients.
ce_r = np.random.default_rng(1497); ce_N, ce_D, ce_V = 512, 64, 5000
ce_h = ce_r.normal(size=(ce_N, ce_D)); ce_W = ce_r.normal(0, 0.05, (ce_D, ce_V)); ce_y = ce_r.integers(0, ce_V, ce_N)
def ce_full(h, W, y):
    z = h @ W; m = z.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
    p = np.exp(z - lse[:, None]); p[np.arange(len(y)), y] -= 1; p /= len(y)
    return (lse - z[np.arange(len(y)), y]).mean(), p @ W.T, h.T @ p
def ce_chunked(h, W, y, chunk=64):
    loss = 0.0; dh = np.empty_like(h); dW = np.zeros_like(W)
    for s in range(0, len(y), chunk):                                    # only chunk x V logits exist at a time
        l, dh_c, dW_c = ce_full(h[s:s + chunk], W, y[s:s + chunk]); w_ = len(y[s:s + chunk]) / len(y)
        loss += w_ * l; dh[s:s + chunk] = w_ * dh_c; dW += w_ * dW_c
    return loss, dh, dW
ce_a, ce_b = ce_full(ce_h, ce_W, ce_y), ce_chunked(ce_h, ce_W, ce_y)
assert all(close(a_, b_, 1e-10) for a_, b_ in zip(ce_a, ce_b))
print("chunked cross-entropy equals the full computation; logits for 8 x 4096 tokens and a 128k vocabulary: %.1f GB in FP32"
      % (8 * 4096 * 128_000 * 4 / 1e9))
```

## Research directions, 2024–2026

The components of this chapter are still changing. Two results bear directly on what is implemented here. Kosson, Messmer and Jaggi (ICML 2024) gave the rotational-equilibrium account of weight decay derived above and optimisers that control angular updates directly. Zhu, Chen, He, LeCun and Liu ("Transformers without normalization", arXiv:2503.10622, 2025) replaced every normalisation layer of Transformers by an element-wise "dynamic tanh", $\mathrm{DyT}(x)=\gamma\odot\tanh(\alpha x)+\beta$ with a learnable scalar $\alpha$, motivated by the observation that trained LayerNorms map inputs to outputs along S-shaped curves; they report matching the normalised models across vision and language tasks mostly without retuning, while their claim of a speed advantage is preliminary and has been questioned in informal public benchmarks. DyT computes no statistics, so it has no backward-pass corrections at all and no scale invariance, and the analysis of the rotational equilibrium does not apply to the weights it follows. Other active lines are treated in the chapters that own them: optimisers that orthogonalise updates (Muon), schedule-free training and warmup-stable-decay schedules (Chapter 5); FP8 and microscaling formats (Chapters 6 and 40); multi-head latent attention to shrink the key–value cache (Chapters 17, 18 and 44); and on-policy distillation of language models (Chapter 45).

## Interview questions with model answers

**"Your training loss becomes NaN after 10,000 steps in FP16. What do you check?"** Whether the dynamic loss scaler has been reducing its scale (overflow) or never grows (underflow); whether a reduction (softmax denominator, layer-norm variance, loss sum) is accumulated in FP16 instead of FP32; whether a learning-rate warmup or schedule boundary coincides with the spike; whether gradient clipping is applied after unscaling; and whether a particular batch contains extreme values. Switching to BF16 removes most range problems.

**"Why does Adam need bias correction and AdamW decoupled decay?"** The moment averages start at zero, so without correction the early estimates are biased toward zero by a factor $1-\beta^t$; with $\beta_2=0.999$, the second moment would be a thousand times too small after one step, making the first updates too large. Decoupled decay applies the same shrinkage to all weights; L2 added to the gradient is rescaled by Adam's per-parameter denominator, so it regularises unevenly.

**"How much memory does the KV cache of your model need and how would you reduce it?"** Per token: $2\times\text{layers}\times\text{kv heads}\times\text{head dim}\times\text{bytes}$; reduce it with grouped-query or multi-query attention, cache quantisation (8 or 4 bits), sliding-window attention for some layers, paged allocation to remove fragmentation, and by limiting batch-time context.

**"Distillation, pruning or quantisation to make a model cheaper?"** Quantisation is the quickest win for memory-bound inference and needs little or no training; pruning helps when the hardware exploits the structure (2:4, removed heads or layers); distillation into a smaller architecture gives the largest speed-ups but needs a training run and data. They compose: distil, then quantise.

**"Batch norm or layer norm?"** Batch norm for convolutional vision models with reasonable batch sizes, where its regularising noise helps; layer norm (or RMS norm) for sequence models, small or variable batches, and when train and inference behaviour must match.

## Hard interview questions with worked answers

**Q1. "Derive the RMSNorm backward pass. Why does it have one correction term where LayerNorm has two?"** With $u=\gamma\odot g$ and $\hat x=xr$, $dx=r(u-\hat x\thinspace\overline{u\hat x})$, where the bar is the mean over the normalised dimension. LayerNorm's output is invariant to adding a constant to all inputs and to rescaling the centred input, so its gradient has no component along either direction; RMSNorm does not subtract the mean, is invariant only to rescaling, and so removes only the component along $\hat x$. With $\epsilon=0$ the gradient is exactly orthogonal to $x$; with $\epsilon>0$ the radial component is $r\langle u,x\rangle\epsilon/(\overline{x^2}+\epsilon)$. Test it against autograd in float64 and with $\epsilon=0$ check the orthogonality.

**Q2. "Training with label smoothing 0.1 on ten classes, the loss stops at 0.50 and never goes lower. Is something wrong?"** No: the minimum of the smoothed cross-entropy is the entropy of the smoothed target, $H(q)=0.50$ nats here, reached when the model predicts $q$ exactly, with a logit gap of $\log(1+K(1-\varepsilon)/\varepsilon)=4.51$. Monitor the unsmoothed loss or the accuracy instead, and remember that a model trained with smoothing is a worse teacher for distillation.

**Q3. "After switching to focal loss for a detector, the predicted probabilities are systematically too low on confident examples."** Focal loss is not a proper scoring rule: for a label that is positive with probability 0.9 the expected focal loss with $\gamma=2$ is minimised by predicting about 0.69. The ranking is what the loss improves; the probabilities need recalibration on held-out data, with temperature or isotonic scaling, if they are used as probabilities.

**Q4. "A loss spike moved some weights far more than the learning rate. How large can an Adam step be?"** After a quiet period one large gradient gives a step of $\eta(1-\beta_1)/\sqrt{1-\beta_2}\approx3.16\eta$; a sequence of gradients growing by $\beta_2/\beta_1$ per step, as in a diverging run, reaches the Cauchy–Schwarz supremum $(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}\approx7.27\eta$. Clipping the global gradient norm, a lower $\beta_2$ (which shrinks both bounds), or update clipping limit the damage. Conversely, a parameter whose gradients are far below $\epsilon$ hardly moves, because Adam then behaves like SGD with learning rate $\eta/\epsilon$.

**Q5. "Why are LayerNorm gains and biases excluded from weight decay, and what does weight decay do to the weight matrix in front of a LayerNorm?"** Gains and biases are not scale invariant, so decay shrinks them towards zero and fights their purpose. The matrix in front of a normalisation is scale invariant: its gradient is orthogonal to it and scales as the inverse of its norm, so without decay its norm grows and its effective learning rate $\eta/\lVert w\rVert^2$ decays by itself, and with decay it reaches an equilibrium norm $(\eta c^2/(\lambda(2-\eta\lambda)))^{1/4}$ at which it rotates by about $\sqrt{2\eta\lambda}$ per step whatever its gradient scale. Weight decay there sets the effective learning rate; it is not a regulariser.

**Q6. "Our EMA model is worse than the raw model for the first few thousand steps, then better. Why, and what would you change?"** The average lags the iterates by about $\beta/(1-\beta)$ steps, so while the weights still move fast it represents an older model; once the weights fluctuate around a slowly moving optimum it removes noise, by $(1-\beta)(1+a\beta)/((1+\beta)(1-a\beta))$ in variance for iterates with lag-one correlation $a$. Warm up $\beta$, use a zero-initialised average with bias correction, or start averaging later; check that batch-norm statistics are recomputed for the averaged weights and that the average is kept in FP32.

**Q7. "Packing sequences made training faster and the loss lower, but downstream quality fell."** Look for cross-contamination: a causal mask without the block-diagonal restriction lets each document attend to earlier unrelated ones, which lowers the loss on the packed data without teaching anything useful. Check that absolute positions are reset per document (RoPE needs only the mask), that the label at each document boundary is masked, and that the loss normalisation matches the intended weighting of documents.

**Q8. "The loss computation runs out of memory with a 256,000-token vocabulary."** The logits are $B\times T\times V$: for 8 sequences of 4,096 tokens they need 33.6 GB in FP32, and their gradient as much again. The loss is a sum over tokens, so compute it in chunks of tokens, each producing its share of the loss and the gradients with respect to its hidden states and the output matrix, which is exact; or use a fused chunked cross-entropy kernel, or shard the vocabulary across devices with the vocabulary-parallel loss.

## Exercises

**Exercise 149.1.** Derive the batch-norm input gradient formula from $\hat x_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}$.

*Solution.* Write $s=\sqrt{\sigma^2+\epsilon}$ and $g_i=\partial L/\partial\hat x_i=\gamma\thinspace\partial L/\partial y_i$. Then $\partial L/\partial\sigma^2=\sum_ig_i(x_i-\mu)(-\frac12)s^{-3}$ and $\partial L/\partial\mu=-\sum_ig_i/s$ (the term through $\sigma^2$ vanishes because $\sum_i(x_i-\mu)=0$). With $\partial\mu/\partial x_i=1/N$ and $\partial\sigma^2/\partial x_i=2(x_i-\mu)/N$, $\partial L/\partial x_i=g_i/s+\frac{2(x_i-\mu)}{N}\partial L/\partial\sigma^2+\frac1N\partial L/\partial\mu$, which simplifies to $\frac{1}{Ns}(Ng_i-\sum_jg_j-\hat x_i\sum_jg_j\hat x_j)$.

**Exercise 149.2.** With 64 layers, what checkpoint spacing minimises peak activation memory in the scheme of the laboratory, and what is the extra compute?

*Solution.* Memory is about $64/k+k$ activations, minimised at $k=8$ (16 activations instead of 64); the extra compute is one more forward pass over each segment, about 33 percent of the training step's compute if the backward pass costs twice the forward.

**Exercise 149.3.** A weight tensor has values in $[-0.1,0.1]$ except one value of 8. Estimate the int8 symmetric quantisation step with and without the outlier, and propose two remedies.

*Solution.* With the outlier, $s=8/127\approx0.063$, so values in $[-0.1,0.1]$ map to only about 3 integer levels each side; without it, $s=0.1/127\approx7.9\times10^{-4}$. Remedies: per-channel or per-group scales (the outlier affects only its group), keep outliers in higher precision, or clip the range at a percentile chosen to minimise the reconstruction error.

**Exercise 149.4.** Why is the KV-cache decoding step in the laboratory correct without a causal mask?

*Solution.* At step $t$ the cache contains keys and values only for positions $1$ to $t$; future positions have not been computed, so attending to everything in the cache is exactly causal attention for the newest query.

**Exercise 149.5.** Show that the smoothed cross-entropy is minimised at $p=q$ and compute the minimum and the optimal logit gap for $K=1000$ and $\varepsilon=0.1$.

*Solution.* $-\sum_kq_k\log p_k=H(q)+\mathrm{KL}(q\Vert p)\ge H(q)$ with equality iff $p=q$. For $K=1000$, $q_y=0.9001$ and $q_k=10^{-4}$, so the gap is $\log(9001)\approx9.11$, and the minimum loss is $-0.9001\log0.9001-999\times10^{-4}\log10^{-4}\approx0.0948+0.920=1.015$ nats.

**Exercise 149.6.** Derive the focal-loss gradient for a negative example ($y=0$, loss $`-p^\gamma\log(1-p)`$) and check that it reduces to $p$ at $\gamma=0$.

*Solution.* $d\ell/dp=-\gamma p^{\gamma-1}\log(1-p)+p^\gamma/(1-p)$, and multiplying by $dp/dz=p(1-p)$ gives $p^\gamma\big(p-\gamma(1-p)\log(1-p)\big)$. At $\gamma=0$ this is $p$, the cross-entropy gradient $\sigma(z)-0$.

**Exercise 149.7.** Show that $\lvert m_t\rvert/\sqrt{v_t}$ for Adam (without bias correction) is bounded by $(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}$ when $\beta_1^2< \beta_2$, and evaluate it for $\beta_2=0.95$, a common choice for language models.

*Solution.* By Cauchy–Schwarz, $\big(\sum_sa_sg_s\big)^2\le\big(\sum_sa_s^2/b_s\big)\big(\sum_sb_sg_s^2\big)$ with $a_s=(1-\beta_1)\beta_1^{t-s}$ and $b_s=(1-\beta_2)\beta_2^{t-s}$, and $\sum_sa_s^2/b_s\le\frac{(1-\beta_1)^2}{1-\beta_2}\sum_{k\ge0}(\beta_1^2/\beta_2)^k=\frac{(1-\beta_1)^2}{(1-\beta_2)(1-\beta_1^2/\beta_2)}$. For $\beta_1=0.9$ and $\beta_2=0.95$: $0.1/\sqrt{0.05\times(1-0.81/0.95)}=0.1/\sqrt{0.05\times0.1474}=1.165$, so a lower $\beta_2$ makes Adam's step much closer to bounded by $\eta$.

**Exercise 149.8.** For a scale-invariant weight under SGD with decoupled weight decay, show that the equilibrium squared norm satisfies $N^2=\eta c^2/(\lambda(2-\eta\lambda))$ and that the time to approach it is of order $1/(\eta\lambda)$ steps.

*Solution.* At a fixed point $N=(1-\eta\lambda)^2N+\eta^2c^2/N$, so $N^2(2\eta\lambda-\eta^2\lambda^2)=\eta^2c^2$. Linearising $N_{t+1}=f(N_t)$ around $N^\ast$: $f'(N^\ast)=(1-\eta\lambda)^2-\eta^2c^2/N^{\ast2}=(1-\eta\lambda)^2-\eta\lambda(2-\eta\lambda)=1-4\eta\lambda+2\eta^2\lambda^2$, so deviations shrink by about $1-4\eta\lambda$ per step and decay over about $1/(4\eta\lambda)$ steps.

**Exercise 149.9.** Show that for independent iterates ($a=0$) the EMA variance ratio is $(1-\beta)/(1+\beta)$, and compare with a uniform average of the last $W$ iterates with the same "effective window".

*Solution.* $\mathrm{Var}(\bar x)=(1-\beta)^2\sum_i\beta^{2i}\mathrm{Var}(x)=\frac{(1-\beta)^2}{1-\beta^2}\mathrm{Var}(x)=\frac{1-\beta}{1+\beta}\mathrm{Var}(x)$. A uniform window of $W$ independent iterates gives $1/W$; matching $1/W=(1-\beta)/(1+\beta)$ gives $W=(1+\beta)/(1-\beta)\approx2/(1-\beta)$, twice the nominal window $1/(1-\beta)$, because the exponential weights are concentrated on the recent iterates.

## Fundamentals and follow-up

### Deep-learning component checks

**Fundamentals.** An attention implementation normalizes over keys. In a row with exactly one valid key, what weight should that key receive?

**Follow-up.** How can a small test detect that a batched attention implementation normalizes across queries instead?

### Worked solutions

**Fundamentals.** It receives weight one, since its exponential is the entire denominator. Excluded keys contribute zero probability.

**Follow-up.** Build a case with two queries and three keys and distinct, nonuniform logits. Compare against hand-computed row softmaxes and verify that each query's valid-key weights sum to one. Use distinguishable value vectors, such as separate basis vectors in this small example, so the returned attention output exposes the weights directly.

## Further reading

Sergey Ioffe and Christian Szegedy, "Batch normalization" (ICML 2015); Kaiming He et al., "Delving deep into rectifiers" (ICCV 2015) for He initialisation; Diederik Kingma and Jimmy Ba, "Adam" (ICLR 2015), and Ilya Loshchilov and Frank Hutter, "Decoupled weight decay regularization" (ICLR 2019); Paulius Micikevicius et al., "Mixed precision training" (ICLR 2018); Tianqi Chen et al., "Training deep nets with sublinear memory cost" (2016); Geoffrey Hinton, Oriol Vinyals and Jeff Dean, "Distilling the knowledge in a neural network" (2015); Jonathan Frankle and Michael Carbin, "The lottery ticket hypothesis" (ICLR 2019); Tsung-Yi Lin et al., "Focal loss for dense object detection" (ICCV 2017); Tomas Mikolov et al., "Distributed representations of words and phrases" (NeurIPS 2013); Omer Levy and Yoav Goldberg, "Neural word embedding as implicit matrix factorization" (NeurIPS 2014); Elias Frantar et al., "GPTQ" (ICLR 2023). Chapters 13, 40, 44 and 45 develop the theory.

For the material added in this edition: Rafael Müller, Simon Kornblith and Geoffrey Hinton, "When does label smoothing help?" (NeurIPS 2019); Jishnu Mukhoti et al., "Calibrating deep neural networks using focal loss" (NeurIPS 2020); Biao Zhang and Rico Sennrich, "Root mean square layer normalization" (NeurIPS 2019); Twan van Laarhoven, "L2 regularization versus batch and weight normalization" (2017); Atli Kosson, Bettina Messmer and Martin Jaggi, "Rotational equilibrium: how weight decay balances learning across neural networks" (ICML 2024); Boris Polyak and Anatoli Juditsky, "Acceleration of stochastic approximation by averaging" (*SIAM Journal on Control and Optimization*, 1992); Tero Karras et al., "Analyzing and improving the training dynamics of diffusion models" (CVPR 2024), for post-hoc EMA; Mario Michael Krell et al., "Efficient sequence packing without cross-contamination" (arXiv:2107.02027, 2021); Jiachen Zhu, Xinlei Chen, Kaiming He, Yann LeCun and Zhuang Liu, "Transformers without normalization" (arXiv:2503.10622, 2025).
