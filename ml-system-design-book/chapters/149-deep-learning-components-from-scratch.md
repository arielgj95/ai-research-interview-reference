# Deep-learning training components and efficiency techniques from scratch

This chapter builds the small parts of a training program by hand: losses, normalisation layers, optimisers, number formats, memory-saving methods, cached decoding, compression and data preparation. In an interview you may be asked to write any of them in twenty minutes, and then to explain why your version is right.

It helps to decide what you expect before you run the code. For a loss, choose a prediction for which the direction of the gradient is obvious. For a normalisation layer, change one input and ask which outputs should change. For a method that saves memory, count the arrays you keep and the work you repeat. A comparison with a library tells you *that* something is different. These small expectations tell you *where* to look.

Every section follows the same order. First comes the idea in words, then a small example that you can check with a calculator, then the general formula, then the code. The code uses NumPy where possible and is compared with a formula or with the automatic derivatives of PyTorch. The blocks share variables, so run them in order.

Some notation is used everywhere. A **parameter** or **weight** is a number that training changes. The **gradient** of a loss is the list of its derivatives with respect to the parameters, and it says how the loss changes if each parameter is increased a little. The **learning rate** $\eta$ is the size of a training step. The symbol $\log$ means the natural logarithm. The symbol $\odot$ means multiplication element by element. For a vector $x$, $\lVert x\rVert$ is its length, the square root of the sum of the squared entries.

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

A loss is a penalty for a prediction. Its derivative tells the optimiser how to change the prediction.

**Squared, absolute and Huber loss.** The target is a number $y$, the prediction is $\hat y$, and the error is $e=\hat y-y$. The squared loss is $e^2/2$, and its derivative with respect to the prediction is $e$. So an error of 3 pulls six times as hard as an error of 0.5. One wild target can then decide the whole update. The absolute loss $\lvert e\rvert$ has derivative $+1$ for a positive error and $-1$ for a negative one, so every error pulls equally hard. This is robust, but near the solution the pull does not become smaller, and at $e=0$ the derivative jumps. There the code has to choose a value between $-1$ and $1$, called a subgradient. Usually it is 0.

The Huber loss combines both. It has a threshold $\delta>0$. For $\lvert e\rvert\le\delta$ it is the squared loss $e^2/2$. For a larger error it is the straight line $\delta(\lvert e\rvert-\delta/2)$. At $\lvert e\rvert=\delta$ both formulas give $\delta^2/2$ and both have slope $\delta$, so the two pieces join without a jump or a corner. The derivative is simply $e$ cut to the interval from $-\delta$ to $\delta$.

With $\delta=1$, an error of $0.5$ has the loss $0.125$ and the gradient $0.5$. An error of $3$ has the loss $1\cdot(3-0.5)=2.5$ and the gradient $1$. The squared loss would have given $4.5$ and $3$.

The choice of loss is also a choice of noise model. If the noise around the prediction is Gaussian with a fixed variance, the negative log-likelihood is the squared loss up to a factor and a constant, and the best single prediction is the mean. For Laplace noise with a fixed scale it is the absolute loss, and the best single prediction is the median.

**Binary cross-entropy from logits.** The label $y$ is 0 or 1. The model produces a score $z$, called the **logit**, which can be any number. The sigmoid turns it into a probability, $p=\sigma(z)=1/(1+e^{-z})$. Binary cross-entropy is $-y\log p-(1-y)\log(1-p)$: minus the logarithm of the probability given to the label that occurred.

Do not compute $p$ first and take its logarithm afterwards. For $z=-1000$ the computer rounds $p$ to 0, and $\log0$ is minus infinity. Insert the sigmoid by hand instead. Since $\log p=-\log(1+e^{-z})$ and $\log(1-p)=-\log(1+e^{z})$, the loss is

```math
\ell=y\log(1+e^{-z})+(1-y)\log(1+e^{z}).
```

The function $\log(1+e^{a})$ is called **softplus**. NumPy computes it safely as `np.logaddexp(0, a)`. Its derivative is $e^a/(1+e^a)=\sigma(a)$. Now use the chain rule on both terms. The first has $a=-z$, which brings a factor $-1$. The derivative of the loss is $-y\sigma(-z)+(1-y)\sigma(z)$. Because $\sigma(-z)=1-p$, this is $-y+yp+p-yp=p-y$. The gradient is prediction minus label.

For $z=2$ and $y=1$: $p=0.8808$, the loss is $\log(1+e^{-2})=0.1269$ and the gradient is $0.8808-1=-0.1192$. The negative sign says that increasing $z$ lowers the loss, which is right for a positive label.

**Softmax cross-entropy.** With $K$ classes the model gives $K$ logits, and softmax makes probabilities, $p_k=e^{z_k}/\sum_je^{z_j}$. The target is a list of probabilities $q$. For an ordinary label, $q$ is **one-hot**: 1 for the true class and 0 for the others. The loss is $-\sum_kq_k\log p_k$ and its gradient with respect to the logits is again prediction minus target, $p-q$ (Chapter 2 derives it).

**Label smoothing** moves a small part $\varepsilon$ of the target away from the true class and spreads it evenly over all $K$ classes. The true class gets $1-\varepsilon+\varepsilon/K$, and every other class gets $\varepsilon/K$. Take $K=3$, $\varepsilon=0.1$, true class 1 and logits $(2,1,0)$. Then $p=(0.6652,0.2447,0.0900)$ and $q=(0.9333,0.0333,0.0333)$. The plain loss is $-\log0.6652=0.4076$. The smoothed loss is $0.9333\cdot0.4076+0.0333\cdot1.4076+0.0333\cdot2.4076=0.5076$. The gradient $p-q$ is $(-0.2681,0.2114,0.0567)$, and its entries add up to zero, because both $p$ and $q$ add up to one.

**Focal loss** gives easy examples less weight. Let $p_t$ be the probability that the model gives to the label that occurred. The focal loss is $-(1-p_t)^\gamma\log p_t$ with $\gamma\ge0$. At $\gamma=0$ it is cross-entropy. For an easy example with $p_t=0.9$ and $\gamma=2$, the factor is $0.1^2=0.01$, so the loss falls from $0.1054$ to $0.00105$. For a hard example with $p_t=0.1$ the factor is $0.9^2=0.81$, and the loss only falls from $2.303$ to $1.865$. The method was made for object detection, where one image has perhaps a hundred thousand easy background boxes and a few objects. Without the factor, the sum of the many tiny losses is larger than the losses of the objects.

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

**Label smoothing has a finite best answer.** Suppose we may choose the logits of one example freely. Which logits give the smallest smoothed loss? The cross-entropy can be split into two parts:

```math
-\sum_kq_k\log p_k=\underbrace{-\sum_kq_k\log q_k}_{H(q)}+\underbrace{\sum_kq_k\log\frac{q_k}{p_k}}_{\mathrm{KL}(q\Vert p)}.
```

To see that this is true, write $\log(q_k/p_k)$ as $\log q_k-\log p_k$. The terms with $\log q_k$ cancel. The first part, the **entropy** of the target, does not depend on the model. The second part, the Kullback–Leibler divergence, is never negative, and it is zero only for $p=q$ (this fact is called Gibbs' inequality). So the smallest loss is reached at $p=q$, and its value is $H(q)$, not zero.

A softmax can produce exactly $q$, because no entry of $q$ is zero. For a softmax, $\log(p_y/p_k)=z_y-z_k$, since the common denominator cancels. So the best gap between the logit of the true class $y$ and any other logit is

```math
z_y-z_k=\log\frac{q_y}{q_k}=\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K}=\log\Big(1+\frac{K(1-\varepsilon)}{\varepsilon}\Big).
```

For $K=10$ and $\varepsilon=0.1$ this is $\log91=4.51$, and the smallest loss is $0.5003$ nats. (A nat is the unit of information when the logarithm is natural.) Without smoothing there is no best gap: the loss keeps falling as the logits grow, and this is one reason why networks become overconfident.

Two consequences are often asked about. First, a smoothed training loss that stops near $0.50$ is not stuck. It is close to the floor. Second, smoothing gives every wrong class the same target. So it removes information about which wrong classes are similar to the true one. Müller, Kornblith and Hinton (2019) found that label smoothing improves calibration and makes the clusters of the last hidden layer tighter, but that a teacher trained with it produces worse students, because distillation needs exactly this information about the wrong classes.

**The gradient of the focal loss.** Take a positive label, so $p_t=p=\sigma(z)$ and $\ell=-(1-p)^\gamma\log p$. This is a product, so its derivative with respect to $p$ has two parts:

```math
\frac{d\ell}{dp}=\gamma(1-p)^{\gamma-1}\log p-\frac{(1-p)^\gamma}{p}.
```

Now multiply by the derivative of the sigmoid, $dp/dz=p(1-p)$. In the first part, $(1-p)^{\gamma-1}(1-p)=(1-p)^\gamma$. In the second, $p$ cancels and one more factor $1-p$ appears. Take $(1-p)^\gamma$ out of both:

```math
\frac{d\ell}{dz}=(1-p)^\gamma\big(\gamma p\log p-(1-p)\big).
```

At $\gamma=0$ this is $p-1$, the gradient of cross-entropy. At $z=0$ we have $p=0.5$, and for $\gamma=2$ the gradient is $0.25(2\cdot0.5\cdot(-0.6931)-0.5)=-0.2983$, compared with $-0.5$ for cross-entropy. As $p$ approaches 1, the factor $(1-p)^\gamma$ goes to zero much faster than $1-p$ alone, so well-classified examples stop contributing.

**The focal loss does not reward honest probabilities.** Suppose that for some input the label is 1 in 90 percent of the cases. An honest model says $0.9$. A loss is called a **proper scoring rule** if the honest answer has the smallest expected loss (Chapter 11). Cross-entropy is proper. With the true rate $r$, the expected loss is $-r\log p-(1-r)\log(1-p)$, its derivative is $-r/p+(1-r)/(1-p)$, and this is zero exactly at $p=r$.

The focal loss is not proper for $\gamma>0$. For $r=0.9$ and $\gamma=2$, the honest answer $p=0.9$ has the expected loss $0.9\cdot0.1^2\cdot0.1054+0.1\cdot0.9^2\cdot2.3026=0.1875$. The answer $p=0.694$ has only $0.0878$. So a model that minimises the focal loss learns to say $0.694$. For $\gamma=1$ the best answer is $0.774$, and for $\gamma=3$ it is $0.647$. The order of the examples can still be good, but the numbers are not probabilities. If you need probabilities, measure calibration on held-out data and then recalibrate if necessary.

In practice, focal loss with a moderate $\gamma$ often *improves* the calibration of large networks. Mukhoti et al. (2020) explain why. Up to a constant, the focal loss is at least $\mathrm{KL}(q\Vert p)-\gamma H(p)$, so making it small also keeps the entropy $H(p)$ of the predictions up. Networks trained with cross-entropy are usually too confident, and a push towards less confidence corrects this. Whether the correction is too weak, right or too strong has to be measured.

The laboratory runs gradient descent on the logits of one example with $\varepsilon=0.1$ and $K=10$ and finds the predicted gap $4.5109$ and the floor $0.5003$. It compares the focal gradient with automatic differentiation for $\gamma=0,1,2$, and it finds the best answers above by trying a fine grid of probabilities.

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

A positive label with the logit $z=-1000$ is an extremely wrong prediction. The probability $\sigma(-1000)$ rounds to zero, and its logarithm is minus infinity. The softplus form gives $\log(1+e^{1000})$, which is 1000 for all practical purposes. So the test with one extreme logit separates a safe implementation from an unsafe one in a single line.

The focal loss needs one more care. Let $s=z$ for a positive label and $s=-z$ for a negative one. Then the probability of the label that occurred is $p_t=\sigma(s)$, and $\log p_t=-\log(1+e^{-s})$. The factor $1-p_t$ is dangerous when $p_t$ is very close to 1, because the subtraction loses almost all digits. The function `expm1(a)` computes $e^a-1$ accurately for small $a$, so $1-p_t$ is computed as `-expm1(log_pt)`. The code above checks both correct and wrong extreme logits. The loss is described in [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).

## Batch normalisation, forward and backward

Batch normalisation rescales each feature so that, over the current batch, it has mean 0 and variance 1. Then it lets the network choose a new scale and a new mean.

**Forward.** Look at one feature and a batch of $N$ examples with the values $x_1,\ldots,x_N$. The layer computes the mean $\mu=\frac1N\sum_ix_i$, the centred values $c_i=x_i-\mu$ and the variance $v=\frac1N\sum_ic_i^2$. It then multiplies by $r=1/\sqrt{v+\epsilon}$, where the small number $\epsilon>0$ prevents a division by zero. The result is $\hat x_i=c_ir$. Finally the layer applies a learned scale $\gamma$ and a learned shift $\beta$, so the output is $y_i=\gamma\hat x_i+\beta$. With several features, each column is treated separately.

Take $x=(1,3,5)$, $\gamma=2$, $\beta=1$ and $\epsilon=0$. The mean is 3 and the centred values are $(-2,0,2)$. The variance is $8/3$ and $r=0.6124$. So $\hat x=(-1.2247,0,1.2247)$ and $y=(-1.449,1,3.449)$.

**Backward.** The rest of the network sends back one gradient for each output, $g_i=\partial L/\partial y_i$. The two learned numbers are easy. Because $y_i=\gamma\hat x_i+\beta$, the gradient of the scale is $\sum_ig_i\hat x_i$ and that of the shift is $\sum_ig_i$. The gradient with respect to $\hat x_i$ is $u_i=\gamma g_i$.

The input is harder. If you change one input $x_j$, you also change the mean and the variance, and these are used for *all* rows. So every output depends on every input. We go step by step. The notation $\mathbb{1}[i=j]$ means 1 if $i=j$ and 0 otherwise.

The centred value is $c_i=x_i-\mu$, and $\mu$ contains $x_j/N$. So $\partial c_i/\partial x_j=\mathbb{1}[i=j]-\frac1N$.

The variance is the average of $c_i^2$. By the chain rule its derivative is $\frac2N\sum_ic_i(\mathbb{1}[i=j]-\frac1N)$. The first part of the bracket picks out $c_j$. The second part gives $-\frac1N\sum_ic_i$, which is zero, because centred values add up to zero. So

```math
\frac{\partial v}{\partial x_j}=\frac{2c_j}{N},\qquad
\frac{\partial r}{\partial x_j}=-\frac12(v+\epsilon)^{-3/2}\cdot\frac{2c_j}{N}=-\frac{r^3c_j}{N}.
```

The second equation is the chain rule for $r=(v+\epsilon)^{-1/2}$, and $(v+\epsilon)^{-3/2}$ is the same as $r^3$.

Now use the product rule on $\hat x_i=c_ir$. It gives $r(\mathbb{1}[i=j]-\frac1N)-c_i\frac{r^3c_j}{N}$. Since $c_ir=\hat x_i$ and $c_jr=\hat x_j$, one factor $r$ can be taken out:

```math
\frac{\partial\hat x_i}{\partial x_j}=r\Big(\mathbb{1}[i=j]-\frac1N-\frac{\hat x_i\hat x_j}{N}\Big).
```

Multiply by $u_i$ and add over all $i$:

```math
\frac{\partial L}{\partial x_j}
=r\left(u_j-\frac{1}{N}\sum_i u_i-\frac{\hat x_j}{N}\sum_i u_i\hat x_i\right).
```

Each term has a meaning. The first is the direct effect of $x_j$ on its own output. The second is the effect through the mean, and the third is the effect through the variance.

Continue the example with $g=(1,0,0)$, so only the first output matters. Then $u=(2,0,0)$, the mean of $u$ is $0.6667$ and $\frac1N\sum_iu_i\hat x_i=2\cdot(-1.2247)/3=-0.8165$. The three input gradients are $0.6124(2-0.6667-1)=0.2041$, then $0.6124(0-0.6667-0)=-0.4082$, then $0.6124(0-0.6667+1)=0.2041$. The first *output* depends on all three inputs.

**Two free checks.** The gradients add up to zero: $0.2041-0.4082+0.2041=0$. This must hold, because adding the same number to every input changes nothing after the mean is subtracted. Also, $\sum_jx_j\thinspace\partial L/\partial x_j$ is $1\cdot0.2041-3\cdot0.4082+5\cdot0.2041=0$. This must hold for $\epsilon=0$, because multiplying all inputs by a positive number changes nothing either. With $\epsilon>0$ the second check is only approximately true.

**Training and evaluation are different.** In training, the layer uses the statistics of the batch. At inference there may be only one example, so the layer uses **running statistics**: averages of the means and variances seen during training. One detail is asked about often. PyTorch normalises with $v$, which divides by $N$. But it updates the running variance with $Nv/(N-1)$, the unbiased estimate, which is $4$ instead of $2.667$ in our example. This is also why the training pass needs at least two rows.

Batch normalisation has weak points. With small batches the statistics are noisy. With padded sequences of different lengths it is not clear which positions should count. The output of one example depends on the other examples in the batch. **LayerNorm** avoids all of this: it computes the mean and the variance over the features of one row. **RMSNorm** is simpler still. It divides a row by its root mean square and does not subtract the mean. The method is described in [Ioffe and Szegedy, Batch Normalization, Section 3](https://proceedings.mlr.press/v37/ioffe15.html).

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

RMSNorm works on one row $x$ with $D$ features. It computes $r=1/\sqrt{\frac1D\sum_jx_j^2+\epsilon}$, then $\hat x=xr$, then $y=\gamma\odot\hat x$, where $\gamma$ holds one learned gain for each feature.

Take $x=(3,4)$, gains 1 and $\epsilon=0$. The mean square is $(9+16)/2=12.5$, so $r=1/3.5355=0.2828$ and $\hat x=(0.8485,1.1314)$. The mean of the squares of $\hat x$ is 1, as it should be. LayerNorm would first subtract the mean 3.5 and return $(-1,1)$. For two features, LayerNorm always gives $\pm1$ and loses everything but the order. RMSNorm keeps more.

For the backward pass, let $g$ be the incoming gradient and $u=\gamma\odot g$ the gradient with respect to $\hat x$. The input $x_i$ acts directly on $\hat x_i$ and through $r$ on every entry. By the chain rule, $\partial r/\partial x_i=-\frac12r^3\cdot\frac{2x_i}{D}=-\frac{r^3x_i}{D}$. The product rule on $\hat x_j=x_jr$, summed with the weights $u_j$, gives

```math
\frac{\partial\hat x_j}{\partial x_i}=r\thinspace\mathbb{1}[i=j]-\frac{r^3x_jx_i}{D},\qquad
\frac{\partial L}{\partial x_i}=r\Big(u_i-\hat x_i\cdot\frac1D\sum_ju_j\hat x_j\Big).
```

The gradient of the gains is $g\odot\hat x$, added over all rows. In the example with $g=(1,0)$, the average $\frac1D\sum_ju_j\hat x_j$ is $0.8485/2=0.4243$. The input gradient is $0.2828(1-0.8485\cdot0.4243)=0.1810$ and $0.2828(0-1.1314\cdot0.4243)=-0.1358$.

There is one correction term, not two, because there is no mean to correct for. LayerNorm subtracts a mean, so it has both corrections. Its backward pass is the batch-normalisation formula with features in place of examples.

**The gradient is orthogonal to the input.** Multiply: $3\cdot0.1810-4\cdot0.1358=0$. Two vectors whose product sum is zero are **orthogonal**: they stand at a right angle. The reason is again that rescaling $x$ does not change the output. So moving along $x$ changes nothing, and the gradient has no part in this direction. In matrix form with $\epsilon=0$, the table of derivatives is $r(I-\hat x\hat x^\top/D)$. Since $\lVert\hat x\rVert^2=D$, the bracket is the projection that removes the direction of $x$.

With $\epsilon>0$ a small part remains. Let $s=\frac1D\sum_jx_j^2$ be the mean square of the row. Multiply the input gradient by $x_i$ and add over $i$. The first part gives $r\langle u,x\rangle$, where $\langle u,x\rangle=\sum_iu_ix_i$. In the second part, $\hat x=rx$ appears twice, so it gives $r\cdot r^2s\langle u,x\rangle$, and $r^2s=s/(s+\epsilon)$. The difference is

```math
\Big\langle\frac{\partial L}{\partial x},x\Big\rangle=r\langle u,x\rangle\Big(1-\frac{s}{s+\epsilon}\Big)=r\langle u,x\rangle\frac{\epsilon}{s+\epsilon}.
```

For memory, the backward pass needs the row and the single number $r$. LayerNorm needs the row and two numbers, the mean and $r$. Fast implementations recompute $\hat x$ instead of storing it.

The laboratory compares the output, the input gradient and the gain gradient with `torch.nn.functional.rms_norm`, for $\epsilon=10^{-6}$ and for $\epsilon=0$. It also checks the last formula. The product with $x$ is at most $1.5\times10^{-6}$ for $\epsilon=10^{-6}$ and about $3\times10^{-15}$ for $\epsilon=0$, which is rounding error.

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

Before training starts, the weights are random numbers. How large should they be? If they are too small, the signal shrinks a little in every layer and is gone after fifty layers. If they are too large, it explodes.

Take one output of a linear layer, $y=\sum_{j=1}^{n}w_jx_j$. The number of inputs $n$ is called the **fan-in**. Suppose the weights are independent, have mean zero and variance $\sigma_w^2$, and do not depend on the inputs. Look at $y^2$. The mixed products $w_jx_jw_kx_k$ with $j\ne k$ have average zero, because each weight has mean zero. Only the $n$ squares remain, so the average of $y^2$ is $n\sigma_w^2$ times the average of $x_j^2$. To keep the size the same from layer to layer, choose $\sigma_w^2=1/n$.

ReLU, $\max(0,a)$, sets negative values to zero. The values before ReLU are symmetric around zero, so half of the average square is lost. To compensate, **He initialisation** uses $\sigma_w^2=2/n$. **Xavier** (or Glorot) **initialisation** uses $`\sigma_w^2=2/(n_{\text{in}}+n_{\text{out}})`$, where the two numbers are the inputs and outputs of the layer. This is a compromise: the forward signal wants $`1/n_{\text{in}}`$ and the backward signal wants $`1/n_{\text{out}}`$. It suits symmetric functions such as tanh.

The laboratory measures the size after 50 ReLU layers of width 256. He initialisation has the standard deviation $\sqrt{2/256}=0.0884$. The wrong choice $0.5/\sqrt n$ is $0.03125$, about three times smaller. That looks harmless, but the average square is multiplied by $n\sigma_w^2/2=0.25/2=0.125$ in *each* layer. After 50 layers the root mean square is multiplied by $0.125^{25}\approx3\times10^{-23}$. The signal is gone.

Residual connections and normalisation layers make deep networks trainable even if the initialisation is not perfect. Transformers still scale down the last weights of each residual branch, for example by $1/\sqrt{2L}$ for $L$ blocks. There are $2L$ branches, and each adds its variance to the stream. With the factor, the sum of the $2L$ contributions stays about as large as one normal branch (Chapters 13 and 18).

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

An optimiser turns the gradient $g_t$ of step $t$ into a change of the parameters $\theta$. We follow one single parameter through two steps. It starts at $\theta=1$, the learning rate is $\eta=0.1$, and the two gradients are $g_1=2$ and $g_2=1$. Plain gradient descent subtracts $\eta g_t$. The parameter goes from $1$ to $0.8$ and then to $0.7$.

**SGD with momentum** remembers where it was going. It keeps a velocity $v_t=\mu v_{t-1}+g_t$, starting from zero, and updates $\theta\leftarrow\theta-\eta v_t$. With $\mu=0.9$ the velocities are $2$ and $0.9\cdot2+1=2.8$. The parameter goes to $0.8$ and then to $0.52$. If the gradient is always the same number $g$, the velocity approaches $g(1+\mu+\mu^2+\cdots)=g/(1-\mu)$, which is ten times the gradient here. So momentum also makes the steps larger. In a direction where the gradient changes its sign in every step, the contributions cancel, and the zigzag becomes smaller. On a quadratic function with condition number $\kappa$ (largest curvature divided by smallest), well-tuned momentum needs about $\sqrt\kappa$ times fewer steps than gradient descent (Chapter 5).

**Nesterov momentum** uses the gradient at the point where momentum is about to take us. In the form used by PyTorch, the update is $\theta\leftarrow\theta-\eta(g_t+\mu v_t)$. In the example the first step is $0.1(2+0.9\cdot2)=0.38$.

**Adagrad** gives every parameter its own step size. It adds up all squared gradients, $G_t=G_{t-1}+g_t^2$, and divides the step by $\sqrt{G_t}+\epsilon$. Here $G_1=4$, so the first step is $0.1\cdot2/2=0.1$. Then $G_2=5$, and the second step is $0.1\cdot1/2.236=0.0447$. A parameter that rarely receives a gradient has a small sum and therefore takes large steps, which is useful for rare words or features. But the sum never becomes smaller, so the steps shrink for ever. In a long training run of a deep network this is usually a disadvantage.

**RMSProp** replaces the sum by a moving average, $s_t=\rho s_{t-1}+(1-\rho)g_t^2$. Old gradients are forgotten, so the steps do not have to die out. There is a trap at the start. With $\rho=0.99$ and $s_0=0$, the first average is $s_1=0.01\cdot4=0.04$. Its root is $0.2$ although the gradient was 2. The first step is $0.1\cdot2/0.2=1.0$, ten times the learning rate.

**Adam** combines both ideas and repairs the start. It keeps an average of the gradients and an average of their squares:

```math
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2 .
```

Both start at zero, so they are too small in the beginning. How much too small? For a constant gradient $g$, the weights in $m_t$ are $(1-\beta_1)(1+\beta_1+\cdots+\beta_1^{t-1})$. The geometric sum is $(1-\beta_1^t)/(1-\beta_1)$, so $m_t=(1-\beta_1^t)g$. Adam divides by exactly this factor. This is the **bias correction**:

```math
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad \hat v_t=\frac{v_t}{1-\beta_2^t},\qquad \theta\leftarrow\theta-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
```

Use the usual values $\beta_1=0.9$ and $\beta_2=0.999$. In step 1, $m_1=0.2$ and $v_1=0.004$. After the correction, $\hat m_1=0.2/0.1=2$ and $\hat v_1=0.004/0.001=4$. The step is $0.1\cdot2/2=0.1$. The first Adam step is always the learning rate times the sign of the gradient, as long as the gradient is much larger than $\epsilon$. In step 2, $m_2=0.18+0.1=0.28$ and $v_2=0.003996+0.001=0.004996$. The corrected values are $0.28/0.19=1.474$ and $0.004996/0.001999=2.499$, and the step is $0.1\cdot1.474/1.581=0.0932$.

Without any correction, the first step would be $0.1\cdot0.2/\sqrt{0.004}=0.316$, about three times too large. The numerator is ten times too small, but the root in the denominator is about 32 times too small.

**AdamW** adds weight decay, a shrinkage of all weights towards zero. The simplest idea is to add $\lambda\theta$ to the gradient, which is the derivative of the penalty $\frac\lambda2\theta^2$. In Adam this goes wrong, because the added term is also divided by $\sqrt{\hat v}$. Take $\lambda=0.1$ and two weights of size 1. One has typical gradients of size 10, the other of size 0.1. The shrinkage of the first is about $0.1/10=0.01$, and that of the second about $0.1/0.1=1$, both times $\eta$. The weight with large gradients is hardly regularised. AdamW subtracts $\eta\lambda\theta$ directly from the weight instead, outside the division. Every weight then shrinks by the same fraction. This separation is called **decoupled** weight decay and is the usual choice for Transformers.

**Schedules.** The learning rate normally changes during training. A **linear warmup** raises it from almost zero to its maximum over the first hundreds or thousands of steps. Early in training the network changes quickly and Adam's averages rest on few gradients, so large steps are dangerous. Afterwards, **cosine decay** lowers it smoothly:

```math
\eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi q)),
```

where $q$ goes from 0 at the end of the warmup to 1 at the end of training. At $q=0$ the cosine is 1 and the rate is the maximum. At $q=\frac12$ it is 0 and the rate is halfway. At $q=1$ it is $-1$ and the rate is the minimum. With 100 warmup steps, 1,000 steps in total and the maximum $3\times10^{-4}$, step 0 uses $3\times10^{-6}$ and step 550 uses $1.5\times10^{-4}$.

**Gradient clipping** limits the length of the gradient. Put the gradients of all parameters into one long vector and call its length the **global norm**. If it is larger than the limit $c$, multiply every gradient by $c/\lVert g\rVert$. Suppose two tensors have the gradients $[3]$ and $[4]$ and the limit is 1. The global norm is $\sqrt{9+16}=5$, so the result is $[0.6]$ and $[0.8]$. The direction is the same. If you clip each tensor separately, you get $[1]$ and $[1]$, which points in a different direction.

The laboratory writes all six optimisers in NumPy and compares six steps with PyTorch. It does the same for clipping.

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

People often say that Adam moves each parameter by at most the learning rate. This is not true. Let us find the real limit. We look at one parameter after a long time, when the bias corrections are close to 1, and ask how large $\lvert m_t\rvert/\sqrt{v_t}$ can be. This ratio times $\eta$ is the step.

**A single spike.** Suppose the gradient was zero for a long time, and now one large gradient $g$ arrives. Then $m=(1-\beta_1)g$ and $v=(1-\beta_2)g^2$. The size of $g$ cancels in the ratio:

```math
\frac{\lvert m\rvert}{\sqrt v}=\frac{1-\beta_1}{\sqrt{1-\beta_2}}=\frac{0.1}{\sqrt{0.001}}=3.16.
```

So the parameter moves by about three learning rates, no matter how large the spike is. The numerator reacts within about ten steps, but the denominator needs about a thousand.

**The worst case** is not a spike. Write the two averages as sums over the past. With $a_s=(1-\beta_1)\beta_1^{t-s}$ and $b_s=(1-\beta_2)\beta_2^{t-s}$ we have $m_t=\sum_sa_sg_s$ and $v_t=\sum_sb_sg_s^2$. We need the largest possible $m_t$ for a given $v_t$. The **Cauchy–Schwarz inequality** answers this. It says that for any two lists of numbers, $(\sum_sx_sy_s)^2\le(\sum_sx_s^2)(\sum_sy_s^2)$, with equality if one list is a multiple of the other. Choose $x_s=a_s/\sqrt{b_s}$ and $y_s=\sqrt{b_s}g_s$. Their product is $a_sg_s$, so

```math
m_t^2\le\Big(\sum_s\frac{a_s^2}{b_s}\Big)\Big(\sum_sb_sg_s^2\Big)=\Big(\sum_s\frac{a_s^2}{b_s}\Big)v_t .
```

With $k=t-s$, the first sum is $\frac{(1-\beta_1)^2}{1-\beta_2}\sum_k(\beta_1^2/\beta_2)^k$. This is a geometric series. It converges if $\beta_1^2< \beta_2$, and its value is then at most $1/(1-\beta_1^2/\beta_2)$. Take the root:

```math
\frac{\lvert m_t\rvert}{\sqrt{v_t}}\le\frac{1-\beta_1}{\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}}.
```

For the usual values, $\beta_1^2/\beta_2=0.8108$, and the bound is $0.1/\sqrt{0.001\cdot0.1892}=7.27$. Equality needs $y_s$ proportional to $x_s$, so $g_s$ proportional to $a_s/b_s$. This means gradients of one sign that grow by the factor $\beta_2/\beta_1=1.11$ in every step. Growing gradients are typical of a run that is about to diverge. So Adam can take its largest steps exactly when smaller ones are needed. This is one reason for gradient clipping and warmup.

**When $\epsilon$ matters.** For a constant gradient $g$, $\hat m=g$ and $\hat v=g^2$, so the size of the step is $\eta\lvert g\rvert/(\lvert g\rvert+\epsilon)$. If $\lvert g\rvert$ is much larger than $\epsilon$, this is $\eta$. If $\lvert g\rvert=\epsilon$, it is half of that. If $\lvert g\rvert$ is much smaller than $\epsilon$, it is about $(\eta/\epsilon)\lvert g\rvert$: Adam has become plain gradient descent with the learning rate $\eta/\epsilon$. This can happen for parameters with tiny gradients, for example in very wide layers. Then $\epsilon$ is a real setting and not only a protection against division by zero.

The position of $\epsilon$ matters too. PyTorch adds it to the corrected root $\sqrt{\hat v_t}$. Some programs add it to the uncorrected root $\sqrt{v_t}$ and put the correction into the learning rate. The uncorrected root is smaller by the factor $\sqrt{1-\beta_2^t}$, so the same $\epsilon$ then acts as if it were $1/\sqrt{1-\beta_2^t}$ times larger. In step 1 that is about 32 times. After several thousand steps the two versions agree.

The laboratory confirms the numbers, and it compares the spike case with `torch.optim.Adam`. After 5,000 steps with the gradient $10^{-4}$, one gradient of 1 gives a step of $3.154\eta$; the limit is $3.162\eta$. Growing gradients give $7.252\eta$. This is a little less than $7.270\eta$, because the bias correction has not quite vanished. For constant gradients of $10^{-3}$, $10^{-6}$, $10^{-8}$ and $10^{-10}$ with $\epsilon=10^{-8}$, the steps are $1.000$, $0.990$, $0.500$ and $0.010$ times $\eta$.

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

Weight decay is usually explained as regularisation: small weights, simple function. For a weight that stands before a normalisation layer, this explanation cannot be right. The normalisation removes the size of the weight, so a smaller weight gives the same function. What does weight decay do then? It controls how fast the weight can turn.

**The loss sees only the direction.** Let $w$ be such a weight vector. Multiplying it by a positive number $c$ does not change the loss, so $L(cw)=L(w)$. We say that the loss is **scale invariant**. Two facts follow.

First, moving along $w$ changes nothing, so the gradient has no part in the direction of $w$. Formally, take the derivative of $L(cw)=L(w)$ with respect to $c$ at $c=1$. The left side gives $\langle\nabla L(w),w\rangle$ and the right side gives 0. The gradient is orthogonal to the weight.

Second, take the derivative with respect to $w$. The left side gives $c\nabla L(cw)$ and the right side $\nabla L(w)$, so $\nabla L(cw)=\nabla L(w)/c$. A weight that is twice as long has a gradient that is half as long.

A step of length $\eta\lVert\nabla L\rVert$ at a right angle to $w$ turns it by an angle of about $\eta\lVert\nabla L\rVert/\lVert w\rVert$. Because the gradient itself contains another factor $1/\lVert w\rVert$, the angle is proportional to $\eta/\lVert w\rVert^2$. This is the **effective learning rate** (van Laarhoven, 2017; Chapter 5).

**Without weight decay, the weight grows.** The step stands at a right angle to $w$, so Pythagoras gives the new length: $\lVert w_{t+1}\rVert^2=\lVert w_t\rVert^2+\eta^2\lVert g_t\rVert^2$. It can only become larger. Let $N_t=\lVert w_t\rVert^2$, and let $c$ now denote the length of the gradient when the weight has length 1. Then $\lVert g_t\rVert^2=c^2/N_t$ and $N_{t+1}=N_t+\eta^2c^2/N_t$. Take the square of both sides. For large $N_t$ the last small term can be dropped, and $N_{t+1}^2\approx N_t^2+2\eta^2c^2$. So $N_t^2$ grows by about the same amount in each step, and after $t$ steps $N_t\approx\sqrt{2\eta^2c^2t}$. The effective learning rate falls like $1/\sqrt t$, although nobody has asked for a schedule.

**With weight decay, growth and shrinkage balance.** Decoupled decay multiplies $w$ by $1-\eta\lambda$ in each step, so

```math
N_{t+1}=(1-\eta\lambda)^2N_t+\frac{\eta^2c^2}{N_t}.
```

At the balance point $N^\ast$ the value does not change. Move the first term to the left and multiply by $N^\ast$. The bracket $1-(1-\eta\lambda)^2$ is $\eta\lambda(2-\eta\lambda)$, and one factor $\eta$ cancels:

```math
(N^\ast)^2=\frac{\eta c^2}{\lambda(2-\eta\lambda)},\qquad
\tan\theta^\ast=\frac{\eta c/N^\ast}{1-\eta\lambda}=\frac{\sqrt{\eta\lambda(2-\eta\lambda)}}{1-\eta\lambda}\approx\sqrt{2\eta\lambda}.
```

The second formula is the angle $\theta^\ast$ per step. In the right triangle, one side is the step, $\eta c/\lVert w\rVert$, and the other is the shrunk weight, $(1-\eta\lambda)\lVert w\rVert$. Their ratio is the tangent. When $N^\ast$ is inserted, $c$ cancels.

For $\eta=0.1$, $\lambda=0.01$ and $c=1$ we get $(N^\ast)^2=0.1/(0.01\cdot1.999)=5.0025$. So $N^\ast=2.2366$, the length is $1.496$, and the weight turns by about $\sqrt{0.002}=0.0447$ radians per step, or $2.6$ degrees. A weight with a gradient a hundred times larger ends up ten times longer, but it turns by the *same* angle.

Kosson, Messmer and Jaggi (ICML 2024) call this the **rotational equilibrium**. They extend the analysis to AdamW and Lion. For AdamW the angle is again independent of the size of the gradient. For Adam with the penalty inside the gradient it is not. They argue that this balance between layers is part of the reason why decoupled decay works well. Our derivation assumes that the gradient has a fixed length at unit weight. With random gradients, use the average of the squared length in place of $c^2$; the length of the weight then fluctuates around the balance point.

**What this means in practice.** For such weights, $\lambda$ sets the turning speed together with $\eta$. Changing one without the other changes the training dynamics. Reaching the balance takes a time of the order of $1/(\eta\lambda)$ steps. Biases and the gains of normalisation layers are *not* scale invariant. For them, decay really does pull towards zero, which works against their purpose. So they are normally excluded from weight decay (Chapter 5).

The laboratory checks the two facts about the gradient with automatic differentiation. Then it runs the update with random directions orthogonal to the weight. The lengths settle at $0.473$ for $c=0.1$ and $4.729$ for $c=10$, as predicted, and both turn by $0.04473$ radians per step. Without decay, after 20,000 steps with $c=10$, the length is 14 and the angle has fallen to $0.0049$.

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

With a constant learning rate, SGD does not stop at the minimum. Every mini-batch gives a slightly different gradient, so the weights keep moving around the minimum. An average over many steps lies closer to it. The usual method is an **exponential moving average**, or EMA:

```math
\bar\theta_t=\beta\bar\theta_{t-1}+(1-\beta)\theta_t ,
```

with $\beta$ between $0.99$ and $0.9999$. The optimiser continues with the raw weights $\theta_t$. The average is a second copy, which is used for evaluation. Diffusion models use it (Chapter 24), and so do the teacher networks of the self-supervised methods BYOL and DINO (Chapter 25).

If you insert the formula into itself, you find that the weight of the value from $i$ steps ago is $(1-\beta)\beta^i$. The mean age of the values is $\sum_i(1-\beta)\beta^ii=\beta/(1-\beta)$. For $\beta=0.99$ the average describes the model of about 99 steps ago.

**How much noise is removed?** Take one coordinate near a minimum with curvature $h$, and measure it from the minimum. The gradient is $hx$ plus noise, so SGD gives $x_{t+1}=ax_t+\eta\xi_t$, with $a=1-\eta h$ and noise $\xi_t$. Two values that are $k$ steps apart have the correlation $a^k$, because each step keeps the fraction $a$ and adds fresh noise. The variance of the average is a double sum over all pairs of ages $i$ and $j$:

```math
\frac{\mathrm{Var}(\bar x)}{\mathrm{Var}(x)}=(1-\beta)^2\sum_{i,j}\beta^{i+j}a^{\lvert i-j\rvert}.
```

Sort the pairs by their distance $k=\lvert i-j\rvert$. The pairs with $k=0$ give $\sum_i\beta^{2i}=1/(1-\beta^2)$. For a distance $k\ge1$, the smaller age can be any $i$, the other is $i+k$, and there are two orders. This gives $2a^k\beta^k/(1-\beta^2)$. Adding over $k$ gives $\frac{2a\beta}{1-a\beta}$ times $1/(1-\beta^2)$. Together with the first part, $1+\frac{2a\beta}{1-a\beta}=\frac{1+a\beta}{1-a\beta}$. Finally $(1-\beta)^2/(1-\beta^2)=(1-\beta)/(1+\beta)$, so

```math
\frac{\mathrm{Var}(\bar x)}{\mathrm{Var}(x)}=\frac{(1-\beta)(1+a\beta)}{(1+\beta)(1-a\beta)} .
```

For independent values, $a=0$, the ratio is $(1-\beta)/(1+\beta)$, about $1/200$ for $\beta=0.99$. For $a=0.9$ it is $0.0872$, only about $1/11$. Neighbouring values are similar, so they bring less new information. If $a$ approaches 1, the ratio approaches 1 and averaging does not help. The average must cover much more time than the values need to forget their past, which is about $1/(1-a)$ steps.

**Why the average can be worse.** Early in training the weights move fast, and an average that is 99 steps old is simply out of date. The starting value also stays visible for a long time: after 100 steps it still has the weight $0.99^{100}=0.37$. One remedy is to start the average at zero and divide by $1-\beta^t$, as in Adam. Another is to begin with a small $\beta$ and increase it, for example $`\beta_t=\min(\beta,(1+t)/(10+t))`$. A third is to start averaging later.

Two mistakes are common in code. The running means and variances of batch normalisation are not parameters, so a loop over the parameters forgets them. They must be averaged as well or computed again for the averaged weights. And the average must be stored in FP32. For $\beta=0.9999$ each update changes it by one ten-thousandth of the difference, which is lost in the rounding of a 16-bit format (Chapter 40). Karras et al. (CVPR 2024) store regular snapshots, so that the length of the average can be chosen after training.

The laboratory simulates SGD with $a=0.9$ and $\beta=0.99$. Over 400,000 steps the variance ratio is $0.0889$; the formula gives $0.0872$. The difference is sampling error. In a second run the coordinate starts far away, at $10$. At step 100 the raw value is $-0.287$. The average that started at the first value is still at $3.545$, and the corrected one is at $0.446$. So compare the averaged model with the raw one before you trust it, above all early in training.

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

Numbers with 16 bits need half the memory of numbers with 32 bits, and the hardware multiplies them faster. But they can represent less. A floating-point number stores some digits (the **mantissa**) and a power of two (the **exponent**). The mantissa sets the precision, and the exponent sets the range.

FP32 has 8 bits for the exponent and 23 for the mantissa. **FP16** has 5 and 10. Its largest number is 65,504, and everything below about $3\times10^{-8}$ is rounded to zero. **BF16** has 8 and 7, so it has the range of FP32 but only two to three decimal digits (Chapter 6).

Mixed-precision training uses 16 bits where it is safe, mainly in the matrix products. Two things stay in FP32. One is a **master copy** of the weights. Between 1 and 2, the next FP16 number after 1 is $1.00098$. If you add an update of $0.0001$ to the weight 1, the result is rounded back to 1. A thousand such updates are all lost, although together they should give $1.1$. The other is long sums, such as the loss, the denominator of softmax or the variance in a normalisation layer.

**Loss scaling.** In FP16, a gradient of $10^{-8}$ becomes zero. The chain rule is linear, so if you multiply the loss by a number $S$, every gradient is multiplied by $S$. With $S=65{,}536$ the gradient is $6.6\times10^{-4}$ during the backward pass, which FP16 represents well. After the backward pass, convert it to FP32 and divide by $S$.

A **dynamic scaler** finds a good $S$ by itself. If $S$ is too large, some gradient overflows to infinity. The scaler then skips this optimiser step and makes $S$ smaller, for example by one half. After a number of good steps it makes $S$ larger again.

The order of operations is a frequent source of errors. The correct order is: backward pass on the scaled loss, division by $S$, check for infinite or undefined values, clipping, optimiser step, and only then a new $S$. The gradients must be divided by the $S$ that was used to *compute* them, not by the new one. If the gradients of several small batches are added, all of them must use the same $S$. BF16 has the range of FP32, so it normally needs no loss scaling. The method is described in [Micikevicius et al., Mixed Precision Training, Section 3](https://arxiv.org/abs/1710.03740).

In the laboratory, the gradients lie between $10^{-10}$ and $10^{-2}$. It measures how many of them become zero in FP16 with and without scaling, and then tests the scaler.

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

**Question.** A backward pass uses the scale $S=8$ and returns the scaled gradient $[24,32]$. The optimiser clips the gradient norm at 2. This step also completes the number of good steps after which the scale is doubled. Which gradient should the optimiser receive, and which scale does the next backward pass use?

**Answer.** First divide by the scale of this backward pass: $[24,32]/8=[3,4]$. Its length is $\sqrt{9+16}=5$, which is more than 2. Multiply by $2/5$ and get $[1.2,1.6]$. The next backward pass uses $S=16$.

What happens if you clip first? The length of $[24,32]$ is 40. It is cut to 2 and then divided by 8, so the optimiser receives a gradient of length $0.25$, eight times too short. All numbers are finite, so nothing warns you. Training is only slower than it should be. So test the order on a step that really reaches the clipping limit. Test the growth of the scale on a different step that does not reach it. Otherwise clipping can hide an error in the scale.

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

An **activation** is the output of a layer. The backward pass needs it to compute the derivatives. So a normal training step stores the activations of all layers, and the memory grows with the number of layers $L$.

**Activation checkpointing** stores only some of them and computes the others again when they are needed. (The word has a second meaning, a model file saved to disk. Here it means an activation that is kept in memory.)

**An example with 36 layers.** Keep the activation after every sixth layer. That is 6 stored activations. In the backward pass, start with the last segment. Take its first stored activation, compute the six layers again, keep these six activations for a moment, compute the gradients, and free them. Then go to the segment before. At any time there are about $6+6=12$ activations instead of 36.

In general, with one stored activation for every $k$ layers there are about $L/k$ stored ones and up to $k$ temporary ones. The sum $L/k+k$ has the derivative $-L/k^2+1$, which is zero at $k=\sqrt L$. The smallest sum is then $2\sqrt L$. Four times as many layers need only twice the memory.

**The price is time.** Each segment is computed forward a second time. If the forward pass costs $F$ and the backward pass about $2F$, the total rises from $3F$ to $4F$, by about one third. Real programs save this work in part, because they can store the outputs of expensive operations and recompute only cheap ones.

Two details matter. Dropout must use the same random numbers in the second forward pass, or the gradient belongs to a different network. And the method reduces only the memory of activations. Parameters, gradients and optimiser states stay as they are.

The laboratory counts the stored activations of a 36-layer network and compares the gradient with the one from the normal backward pass. The counts are slightly larger than $36$ and $12$, because the input and the ends of the segments are counted too.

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

A language model writes one token at a time. In each attention layer, every token gets three vectors: a **query**, a **key** and a **value**. The query of the current token is compared with the keys of all tokens so far. The resulting weights decide how much of each value goes into the output.

Suppose the model has read three tokens and now adds a fourth. The first three tokens are not allowed to see the fourth one. So their keys and values are exactly the same as before. There is no reason to compute them again. The **key–value cache** stores them. In each step the model computes one new query, key and value, appends the key and the value to the cache, and compares the query with all stored keys.

Without a cache, generating 4 tokens one after the other means processing $1+2+3+4=10$ tokens. With the cache it is 4. For $n$ tokens it is $n(n+1)/2$ against $n$. The cache does not remove everything: step $t$ still compares its query with $t$ keys.

**Memory.** Every layer stores a key and a value for each token and each key–value head. Take 80 layers, 8 key–value heads of dimension 128 and 2 bytes per number. One token needs $2\times80\times8\times128\times2=327{,}680$ bytes, where the first 2 stands for key and value. For 32 sequences with 8,000 tokens each there are 256,000 tokens, and the cache needs $83.9$ GB. This is more than the 80 GB of memory of a large GPU, and the weights of the model are not even counted.

That is why many models have fewer key–value heads than query heads. In **grouped-query attention**, for example, 32 query heads are divided into 8 groups, and the heads of one group share the same keys and values. The cache is then four times smaller. With only one shared head the method is called multi-query attention. Exercise 149.20 builds it.

The code below joins arrays with `concatenate`, because this is easy to read. But it copies the whole cache in each step. A real server writes into memory that was reserved before. The test is the important part: the logits with the cache must equal the logits of the full computation at every position.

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

A large network, the **teacher**, can help to train a small one, the **student**. A normal label says only "this is a 3". The teacher says "a 3 with 90 percent, an 8 with 8 percent, a 7 with 0.1 percent". So the student also learns that a 3 looks more like an 8 than like a 7. Hinton called this information **dark knowledge**.

**Temperature.** A good teacher is often so sure that the small probabilities are almost zero and have no effect on the loss. So the logits are divided by a temperature $T>1$ before softmax. For the teacher logits $(4,2,0)$, softmax gives $(0.867,0.117,0.016)$ at $T=1$ and $(0.506,0.307,0.186)$ at $T=4$. The order is the same, but the small classes now matter.

Let $p$ be the teacher's probabilities at temperature $T$, and $s$ those of the student at the same temperature. The distillation loss is

```math
\ell=T^2\thinspace\mathrm{KL}(p\thinspace\Vert\thinspace s)=T^2\sum_ip_i\log\frac{p_i}{s_i}.
```

Usually it is mixed with the cross-entropy on the true labels: $\alpha\ell+(1-\alpha)\ell_{\mathrm{hard}}$, where the student uses $T=1$ in the second part.

**Why the factor $T^2$?** The teacher is fixed, so only $-\sum_ip_i\log s_i$ depends on the student. The gradient of a cross-entropy with respect to the inputs of softmax is prediction minus target, $s-p$. The input of softmax is $z/T$, so the chain rule adds a factor $1/T$. Without $T^2$ the gradient is $\frac1T(s-p)$.

For large $T$, the difference $s-p$ becomes small as well. Since $e^a\approx1+a$ for small $a$, and if the $K$ logits have mean zero, $s_i\approx\frac1K(1+z_i/T)$. Here $z_i$ are the student's logits; call the teacher's $t_i$. Then $s_i-p_i\approx(z_i-t_i)/(KT)$. So the gradient shrinks like $1/T^2$. Multiplying by $T^2$ gives $(z_i-t_i)/K$, which no longer depends on $T$. This is the gradient of $\frac1{2K}\sum_i(z_i-t_i)^2$. So at a high temperature, distillation means matching the logits with a squared error. The factor also keeps the balance between the two parts of the loss if you change $T$.

For a language model, this loss is applied to the next-token distribution at each position. A simpler version trains the student on texts that the teacher has written. **On-policy distillation** lets the student write the text and the teacher judge it. The student then trains on the kind of text that it really produces (Chapter 45).

The laboratory compares the loss and the gradient with PyTorch. It also shows that the size of the gradient hardly changes between $T=2$ and $T=32$.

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

**Pruning** removes weights that seem unimportant. The simplest sign of importance is the absolute value.

**Unstructured pruning** sets the smallest weights to zero, wherever they are. Usually the network is trained a little more afterwards, and the two steps can be repeated. This keeps accuracy well even if many weights are removed. But a matrix with random zeros is still a full matrix for the GPU, and multiplying by zero takes as long as any other multiplication. So it saves time only with special sparse programs and many zeros.

**Structured pruning** removes whole channels, attention heads or layers. The remaining matrices are smaller and normal, so every program becomes faster. The price is usually more accuracy for the same number of removed weights, because useful weights in a removed group are lost too.

**2:4 sparsity** lies between them. In every group of four neighbouring weights, two must be zero. NVIDIA GPUs since the Ampere generation can use this pattern, with up to twice the speed for matrix products.

Compare them on eight weights, $(5,4,3,0.1)$ and $(0.2,0.1,0.3,0.4)$, with half of them removed. Unstructured pruning keeps the four largest: $5,4,3,0.4$. The 2:4 rule must keep two in each group: $5,4$ and $0.3,0.4$. It loses the important weight 3 and keeps the unimportant $0.3$. This is the price of a regular pattern. A random mask is worse than both, and the laboratory measures the three errors.

The **lottery ticket hypothesis** is the observation that a large network contains small subnetworks that reach the same accuracy when they are trained alone, provided that they start from their original initial values. For larger networks this works only if the weights are set back to values from early in training, not to the very beginning (Chapter 45).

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

**Quantisation** stores numbers as small integers. An integer with 8 bits needs a quarter of the memory of FP32.

**Symmetric quantisation.** Choose a step size $s$, also called the scale. Store the integer $q=\mathrm{round}(x/s)$, and read it back as $\hat x=sq$. For int8 the scale is $s=\max\lvert x\rvert/127$, so the largest value just fits. Suppose the largest absolute value is $1.27$. Then $s=0.01$. The value $0.234$ becomes $23$ and is read back as $0.23$. Rounding moves $x/s$ by at most one half, so the error is at most $s/2=0.005$.

**Asymmetric quantisation** is useful if the values are not centred on zero. After ReLU, for example, they lie between 0 and some maximum, and a symmetric scheme never uses its negative integers. So choose $`s=(x_{\max}-x_{\min})/255`$ and add an integer **zero point** $z$, which represents the real number 0:

```math
q=\mathrm{clamp}\big(\mathrm{round}(x/s)+z,\thinspace0,\thinspace255\big),\qquad \hat x=s(q-z).
```

"Clamp" means that values outside the range are set to its nearest end. For values between $-0.5$ and $2.05$ the scale is $0.01$ and the zero point is 50. The number 1 is stored as 150.

**One outlier spoils everything.** If a single value is $12.7$ instead of $1.27$, the scale is ten times larger. Now $0.234$ becomes 2 and is read back as $0.2$. There are several remedies. Weights often have one scale per output channel, so an outlier affects only its own channel. For 4-bit weights there is often one scale for each group of 32 to 128 values. For activations, LLM.int8() computes the few features with outliers in higher precision, and SmoothQuant moves part of the size of the activations into the weights.

**After or during training.** Post-training quantisation takes a finished model and uses a small data set to choose the scales. GPTQ quantises the weights column by column and changes the remaining ones to compensate for the error (Chapter 45 implements it). AWQ protects the weights that are multiplied by large activations.

**Quantisation-aware training** puts the rounding into the forward pass during training, so that the network can adapt to it. There is one problem. The function `round` is flat between its jumps, so its derivative is zero, and no gradient reaches the weights. The **straight-through estimator** solves this in a simple way: round in the forward pass, but pretend in the backward pass that the derivative is 1. This is not the true gradient, but it is useful in practice. The optimiser keeps the real-valued weights, and they collect small updates until the rounded value jumps. Exercise 149.19 shows a small case in which this finds a much better rounding.

**What becomes faster?** In decoding, a GPU often waits for memory. With 4-bit weights it reads a quarter of the bytes that FP16 needs, so it is faster even if the weights are converted back for the computation. When a long prompt is processed, the arithmetic is usually the limit. Then a gain needs hardware that computes with int8 or FP8 directly.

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

A **word embedding** represents a word by a vector, so that words used in similar ways get similar vectors. Word2vec learns such vectors from a simple task. The **skip-gram** version takes a word from a text, the centre word, and tries to predict the words near it, called context words.

Every word gets two vectors: $u$ for its role as a centre word and $v$ for its role as a context word. The score of a pair is the inner product $u^\top v$. A softmax over the whole vocabulary would be expensive, because each step would need the scores of perhaps a million words.

**Negative sampling** asks an easier question: is this pair real or invented? For each real pair, draw $k$ random words as false contexts, the **negatives**. Then do binary classification. With the centre word $c$, the real context $o$ and the negatives $n_1,\ldots,n_k$,

```math
\ell=-\log\sigma(u_c^\top v_o)-\sum_{j=1}^k\log\sigma(-u_c^\top v_{n_j}).
```

This is binary cross-entropy with label 1 for the real pair and 0 for the others. So the gradient with respect to each score is prediction minus label, and the gradient with respect to a vector is this error times the other vector of the pair:

```math
\frac{\partial\ell}{\partial u_c}=(\sigma(u_c^\top v_o)-1)v_o+\sum_{j=1}^k\sigma(u_c^\top v_{n_j})v_{n_j}.
```

Take $u=(1,0)$, the real context $v=(0.5,1)$ and one negative $n=(1,-1)$. The scores are $0.5$ and $1$, with the probabilities $0.622$ and $0.731$. The gradient is $-0.378(0.5,1)+0.731(1,-1)=(0.542,-1.109)$. A step against it moves $u$ in the direction $(-0.542,1.109)$: more similar to the real context and less similar to the negative.

The negatives are drawn with probability proportional to the count of a word raised to the power $3/4$. This makes rare words a little more frequent than in the text. If one word occurs 81 times and another once, the ratio is $81^{3/4}=27$ instead of 81.

With users and items in place of words, almost the same loss is used in recommendation and search (Chapters 54 and 78). The laboratory trains on an invented text with two topics and checks that words of the same topic get similar vectors.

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

Levy and Goldberg (2014) showed that this training has a simple hidden goal. We need one definition. Let $n_{wc}$ be the number of times the context $c$ occurs near the word $w$, $n_w$ the number of all pairs with the word $w$, $n_c$ the number of all pairs with the context $c$, and $\lvert D\rvert$ the number of all pairs. If $w$ and $c$ had nothing to do with each other, we would expect $n_wn_c/\lvert D\rvert$ common pairs. The **pointwise mutual information**, or PMI, is the logarithm of the real count divided by the expected one:

```math
\mathrm{PMI}(w,c)=\log\frac{n_{wc}\lvert D\rvert}{n_wn_c}.
```

For $n_w=100$, $n_c=200$ and $\lvert D\rvert=1000$ we expect 20 pairs. If we count 40, the PMI is $\log2=0.693$. Zero means independent, and a negative value means that the words avoid each other.

**The derivation.** Suppose that negatives are drawn in proportion to $n_c$, so with the probability $P_n(c)=n_c/\lvert D\rvert$. Let $x$ be the score $u_w^\top v_c$ of one pair of words. This pair occurs $n_{wc}$ times as a real pair. The word $w$ is the centre $n_w$ times, each time with $k$ negatives, so on average the pair occurs $kn_wP_n(c)$ times as a negative. The part of the total objective that contains $x$, to be made as large as possible, is

```math
n_{wc}\log\sigma(x)+kn_wP_n(c)\log\sigma(-x).
```

If the vectors have enough dimensions, every pair can have its own score, independent of the others. So we may set the derivative of each part to zero. The derivative of $\log\sigma(x)$ is $1-\sigma(x)$, and that of $\log\sigma(-x)$ is $-\sigma(x)$. This gives $n_{wc}(1-\sigma(x))=kn_wP_n(c)\sigma(x)$. Because $\sigma(x)/(1-\sigma(x))=e^x$, we get $e^x=n_{wc}/(kn_wP_n(c))$. Insert $P_n(c)$ and take the logarithm:

```math
u_w^\top v_c=\log\frac{n_{wc}\lvert D\rvert}{n_wn_c}-\log k=\mathrm{PMI}(w,c)-\log k .
```

In the example with $k=5$, the best score is $0.693-1.609=-0.916$. So the two sets of vectors together form a factorisation of the PMI matrix, shifted by $\log k$. This connects word2vec with older methods that count words.

Three remarks. With the power $3/4$, the same argument gives a PMI in which $P_n(c)$ is the changed distribution, so rare contexts get smaller scores than with the plain PMI. A pair that never occurs has the PMI minus infinity, so its score is pushed down without limit. And real embeddings have far fewer dimensions than the vocabulary has words. Then not every score can be right, and frequent pairs are fitted better, because they appear in more terms.

The laboratory uses a small world with 8 words in which every pair occurs. With 8 dimensions and $k=5$, all 64 scores agree with $\mathrm{PMI}-\log k$ up to $2.8\times10^{-6}$.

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

Many errors are not in the model but in the data around it.

**Padding and masking.** The sequences of a batch have different lengths, but a tensor is rectangular. So short sequences are filled up with padding tokens. These must be hidden from attention, and they must not count in the loss. Suppose a sequence has two real tokens with the losses 2 and 4 and two padding positions with the loss 0. The correct mean is $6/2=3$. The naive mean over all four positions is $1.5$. Then the size of the gradient depends on how much padding the batch happens to have.

**Bucketing** puts sequences of similar length into the same batch. Take the lengths $2,10,3,9$ and batches of two. In this order the batches are filled up to 10 and 9, which is 38 positions for 24 real tokens. So 37 percent is wasted. Sorted, the batches are $(2,3)$ and $(9,10)$ with 26 positions, and only 8 percent is wasted. Shuffle the *order of the batches* afterwards, so that the model does not see all short texts first.

**Statistics and splits.** Compute means, variances and vocabularies on the training data only. Remove duplicates, also between training and test data. If several rows belong to one user or one patient, put all of them on the same side of the split. Apply random augmentation only to training data.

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

**Packing** goes further than bucketing. It writes several short documents one after the other into one long row, so almost no position is wasted. The result should be the same as if each document were processed alone. Three things are needed.

**First, the attention mask.** The normal causal mask lets a token see everything before it. In a packed row, that includes the documents before its own. Krell et al. (2021) call this error cross-contamination. So token $i$ may see token $j$ only if $j\le i$ *and* both belong to the same document. For documents of the lengths 2 and 3, the allowed pairs form two triangles:

```math
\begin{pmatrix}1&0&0&0&0\\ 1&1&0&0&0\\ 0&0&1&0&0\\ 0&0&1&1&0\\ 0&0&1&1&1\end{pmatrix}.
```

**Second, the positions.** Each document must start at position 0 again. So the positions are $0,1,0,1,2$ and not $0,1,2,3,4$. With learned absolute position vectors this is necessary. Rotary embeddings (RoPE, Chapter 17) use only the *difference* between two positions. Inside a document this difference is the same with and without the reset, so the mask alone is enough.

**Third, the labels.** The last token of a document must not learn to predict the first token of the next one. Hide this position in the loss, or put an end-of-document token there as the target.

There is also a choice for the average of the loss. A mean over all tokens gives long documents more weight. Suppose one document has three tokens with the loss 1 each, and another has one token with the loss 5. The mean over tokens is $8/4=2$, and the mean over documents is $(1+5)/2=3$. Both are possible. Decide which one you want.

Fast programs do not build the large mask. They receive only the borders of the documents, often under the name `cu_seqlens`, and compute each document separately. For the lengths 5, 7 and 4 the borders are $0,5,12,16$. Some pretraining pipelines allow attention across documents that are separated by an end-of-text token. In fine-tuning, where the examples are unrelated conversations, the mask is the safe choice.

The laboratory packs these three documents. With absolute positions, the correct mask and the reset together reproduce the separate results up to rounding error. Without the reset the largest difference is $2.1$, and with only the causal mask it is $2.4$. With RoPE, the correct mask is enough. With only the causal mask the difference is $1.9$.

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

## Debug a training loop that does not learn

"The loss does not go down. What do you do?" is a common question. Guessing takes long. It is better to use a fixed order in which each test is cheap and rules out a whole group of causes.

**1. Look at the data that the model really receives.** Print one batch directly before the forward pass: shapes, types, smallest and largest value, and a few examples *with their labels*. A common error is that inputs and labels were shuffled separately. No optimiser can repair that.

**2. Check the first loss.** An untrained classifier with $K$ classes should give about the same probability to each, so its loss should be near $\log K$. For 10 classes that is $2.30$, and for a vocabulary of 50,000 it is $10.8$. A much larger value means that the first logits are too large. An untrained model knows nothing, so a much smaller value usually means that the loss is computed wrongly, for example because padding positions with the loss zero are counted in the average.

**3. Learn one small batch by heart.** Take 8 to 32 examples, switch off dropout, weight decay and augmentation, and train on the same batch again and again. A network that is large enough should bring the loss close to zero. If it does not, the error is in the model, the loss or the update. Stop here and search. If it does, the program can learn, and you should look at the data, the learning rate and regularisation.

**4. Follow the gradient.** After one backward pass, print for every parameter whether it has a gradient and how large it is. `None` means that the parameter is not connected to the loss, for example because of a `detach`. Zero can mean dead ReLU units. Not-a-number points to a logarithm of zero or an overflow.

**5. Follow the update.** Save a parameter before the step and compare afterwards. If nothing changed, the optimiser may not know the parameter, or the learning rate is zero because of the schedule. As a rough guide, one step often changes a weight matrix by about one thousandth of its length. If it is far more, lower the learning rate.

**6. Check the four classic lines.** Are the old gradients deleted before each backward pass? PyTorch *adds* new gradients to the old ones. Does the loss receive logits, if it expects logits? Applying softmax twice does not cause an error message, but it stops learning early. Is the model in training mode during training and in evaluation mode during evaluation? Is the gradient divided by the loss scale before clipping?

Exercise 149.21 puts three of these errors into a small training loop and finds each with one test.

## Cost and memory of the components

"How much memory does this need, and where does it go?" Most parts can be computed before you write any code.

**Parameters.** Mixed-precision training with Adam needs 16 bytes per parameter: 2 for the BF16 weight, 2 for its gradient, 4 for the FP32 master copy, and $4+4$ for the two averages of Adam. For 7 billion parameters that is 112 GB. An EMA adds 4 bytes, so 28 GB more.

**Activations** depend on the batch size, the sequence length and the number of layers. Chapter 40 counts them for a Transformer. Checkpointing makes them smaller.

**Attention weights.** Each layer has $B\cdot h\cdot T^2$ of them, for the batch size $B$, $h$ heads and the length $T$. For $B=8$, $h=32$ and $T=4096$ with 2 bytes, this is $8.6$ GB for one layer. FlashAttention avoids storing them (Chapter 39).

**Logits.** The output layer produces $B\cdot T\cdot V$ numbers for a vocabulary of size $V$. For 8 sequences with 4,096 tokens and $V=128{,}000$, this is $16.8$ GB in FP32, and the gradient has the same size. This part is easy to forget.

**The remedy for the logits is exact.** The loss is a sum over tokens, so you can compute it in pieces. Take 1,024 tokens, compute their logits, their loss and the gradients, add the results to the totals, and delete the logits. Now only $0.52$ GB of logits exist at one time. One detail matters: each piece computes a *mean*, so multiply it by the share of its tokens before adding. The laboratory checks that the loss and both gradients are the same as in the full computation. If the output matrix is spread over several GPUs, one can also divide the vocabulary instead of the tokens (Chapter 42).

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

Two recent results change how the parts of this chapter are seen. The first is the rotational equilibrium of Kosson, Messmer and Jaggi (ICML 2024), derived above. They also propose optimisers that set the turning angle directly, and report that these need less warmup.

The second is about removing normalisation. Zhu, Chen, He, LeCun and Liu ("Transformers without normalization", arXiv:2503.10622, 2025) noticed that trained LayerNorms map their inputs to outputs along S-shaped curves. They replace the layer by

```math
\mathrm{DyT}(x)=\gamma\odot\tanh(\alpha x)+\beta ,
```

where $\alpha$ is one learned number, and $\gamma$ and $\beta$ are learned for each feature. They report about the same accuracy as with normalisation on several vision and language tasks, mostly without changing other settings. Their speed measurements are preliminary. This layer works on each number alone. So its backward pass needs no correction terms for a mean or a variance. It is also not scale invariant, so the rotational equilibrium does not apply to the weights before it.

Other active topics have their own chapters: schedules and optimisers such as Muon in Chapter 5, FP8 and other small formats in Chapters 6 and 40, latent attention with a smaller cache in Chapters 17, 18 and 44, and on-policy distillation in Chapter 45.

## Interview questions with model answers

**"Your training loss becomes NaN after 10,000 steps in FP16. What do you check?"** First I find the first bad step and the first tensor that is not finite. Then I look at the loss scale before it. If the scale fell again and again, there was overflow. I check whether long sums such as the softmax denominator, the variance in a normalisation layer or the loss are computed in FP32. I check the order: divide by the scale first, then clip. I look at the learning rate at this step, because the end of the warmup is a typical moment. Finally I run the same batch again, since one extreme example can be enough. Changing to BF16 removes most problems with the range. If the error is still there, the cause is probably a too large step or an operation such as the logarithm of zero.

**"Why does Adam need bias correction, and why does AdamW separate the weight decay?"** Both averages start at zero, so after $t$ steps they are too small by the factor $1-\beta^t$. With $\beta_2=0.999$, the average of the squares is a thousand times too small after one step. Its root is about 32 times too small. The average of the gradients is only 10 times too small. So without correction the first step would be about 3.2 times too large. As for weight decay: a penalty added to the gradient is divided by the root of the squared-gradient average. Weights with large gradients are then hardly regularised. AdamW shrinks the weight directly, so every weight shrinks by the same fraction.

**"How much memory does the key–value cache of your model need, and how would you reduce it?"** Per token it is 2 for key and value, times layers, times key–value heads, times the head dimension, times the bytes per number. Then I multiply by the tokens of all sequences that are active at the same time. I can share the key–value heads among several query heads, store the cache with 8 or 4 bits, let some layers see only a recent window, or allocate memory in small blocks so that little is wasted. The first and the third change the model, so they need training or at least a quality test.

**"Distillation, pruning or quantisation to make a model cheaper?"** I first ask what limits the speed. If it is reading the weights from memory, quantisation helps directly and needs little or no training. Pruning helps if the hardware can use the pattern, for example with whole heads or layers removed. Distillation into a smaller architecture can give the largest gain, but it needs data and a training run. They can be combined: distil first, then quantise. In each case I measure quality and real speed on the target hardware, not only the number of parameters.

**"Batch norm or layer norm?"** Batch normalisation works well for convolutional networks for images with batches that are not too small. It uses statistics of the batch in training and stored statistics at inference, so I must take care of both modes. Layer normalisation or RMSNorm computes its statistics inside each example. So it does not depend on the batch size and behaves the same in both modes. That is why it is used for sequences.

## Hard interview questions with worked answers

**Q1. "Derive the RMSNorm backward pass. Why does it have one correction term where LayerNorm has two?"** The forward pass is $\hat x=xr$ with $r=1/\sqrt{\overline{x^2}+\epsilon}$, where the bar means the mean over the $D$ features. Then the gain is applied. Let $u$ be the gradient with respect to $\hat x$, so the gain times the incoming gradient. Changing $x_i$ changes $\hat x_i$ directly and all entries through $r$. The derivative of $r$ is $-r^3x_i/D$. Together this gives $r(u-\hat x\cdot\overline{u\hat x})$.

The correction removes the part along $\hat x$, because rescaling the input does not change the output. LayerNorm also subtracts the mean, so adding a constant to all inputs does not change its output either. This second invariance gives the second correction, the mean of $u$. To test it, I compare with automatic differentiation in float64. With $\epsilon=0$, I also check that the gradient is orthogonal to $x$.

**Q2. "Training with label smoothing 0.1 on ten classes, the loss stops at 0.50 and never goes lower. Is something wrong?"** Not necessarily. The smoothed target has the entropy $-0.91\log0.91-9\cdot0.01\log0.01=0.0858+0.4145=0.5003$. No prediction can have a smaller loss. It is reached when the model predicts exactly the smoothed target, with a gap of $\log91=4.51$ between the logits. So this model fits the training data almost perfectly. To see progress, I plot the loss without smoothing, or the loss minus $0.5003$. The interesting question is now the validation accuracy. I would also mention that such a model is often a weaker teacher for distillation.

**Q3. "After switching to focal loss for a detector, the predicted probabilities are too low on confident examples."** This is expected. If a prediction is right in 90 percent of the cases, the focal loss with $\gamma=2$ is smallest when the model says $0.694$, not $0.9$. It is not a proper scoring rule. The order of the detections can still be good. If the probabilities are used for decisions, I recalibrate them on held-out data, with a method that fits a small monotone function, such as temperature scaling or isotonic regression. Then I check the calibration on data that was not used for the fit.

**Q4. "A loss spike moved some weights far more than the learning rate. How large can an Adam step be?"** After a quiet time, a single large gradient gives a step of $(1-\beta_1)/\sqrt{1-\beta_2}=3.16$ learning rates. The size of the spike does not matter. The worst case is a gradient that grows by about 11 percent in every step, and the limit is $7.27$ learning rates. It follows from the Cauchy–Schwarz inequality. A smaller $\beta_2$ makes both numbers smaller; for $0.95$ the second is $1.17$. Clipping the gradient helps against growth. But it does not remove the factor $3.16$ if the clipped gradient is still far larger than the usual ones. In the other direction, a parameter with gradients far below $\epsilon$ hardly moves.

**Q5. "Why are LayerNorm gains and biases excluded from weight decay, and what does weight decay do to the matrix in front of a LayerNorm?"** The size of a gain or a bias changes the function, so decay pulls it towards zero for no good reason. For the matrix in front of a normalisation layer, the size does not change the function. Its gradient is orthogonal to it and becomes smaller as it grows. Without decay, the matrix grows and learns more and more slowly. With decay, growth and shrinkage reach a balance, at which it turns by about $\sqrt{2\eta\lambda}$ radians per step, whatever the size of its gradient. So decay controls the learning speed there. It does not make the function simpler. One caution: the statement for one weight vector holds exactly only if everything behind it is normalised with $\epsilon=0$.

**Q6. "Our EMA model is worse than the raw model for the first few thousand steps, then better. Why, and what would you change?"** The average describes the model of about $\beta/(1-\beta)$ steps ago. With $\beta=0.999$ that is 999 steps. While the model improves quickly, an old model is a worse model. Later the weights mostly fluctuate, and the average removes part of this noise. I would increase $\beta$ slowly from a small value, or correct for the zero start, or begin averaging later. I would also check that the statistics of batch normalisation fit the averaged weights and that the average is stored in FP32.

**Q7. "Packing sequences made training faster and the loss lower, but downstream quality fell."** The lower loss is a warning. Perhaps tokens can see the documents before their own. I test this directly: change a token in the first document and check that no output of the second document changes. Then I check that absolute positions start again in each document, and that the last token of a document does not have to predict the next document. Finally I look at the average of the loss. Packing can change how much long and short examples count, which can also change the quality.

**Q8. "The loss computation runs out of memory with a 256,000-token vocabulary."** The logits have $B\cdot T\cdot V$ entries. For 8 sequences with 4,096 tokens this is $33.6$ GB in FP32, and their gradient needs the same again. I compute the loss in pieces of, for example, 1,024 tokens. Only $1.05$ GB of logits then exist at one time. In PyTorch I must run the backward pass for each piece, or use checkpointing for it. Otherwise the graph keeps all logits, and nothing is saved. The result is exact if each piece is weighted by its number of tokens. With several GPUs, the vocabulary can be divided among them.

## Exercises

**Exercise 149.1.** Derive the batch-norm input gradient formula from $\hat x_i=(x_i-\mu)/\sqrt{\sigma^2+\epsilon}$.

*Solution.* Here is a second way, with fewer steps than the text. Write $s=\sqrt{\sigma^2+\epsilon}$, and let $g_i$ be the gradient with respect to $\hat x_i$, which is $\gamma$ times the gradient with respect to $y_i$. Treat $\mu$ and $\sigma^2$ as separate quantities and compute three gradients.

First, the variance. Since $\hat x_i=(x_i-\mu)(\sigma^2+\epsilon)^{-1/2}$, its derivative with respect to $\sigma^2$ is $-\frac12(x_i-\mu)/s^3$. So the gradient of the variance is $-\frac{1}{2s^3}\sum_ig_i(x_i-\mu)$.

Second, the mean. The direct effect is $-\frac1s\sum_ig_i$. The mean also appears in the variance, but that derivative is $-\frac2N\sum_i(x_i-\mu)=0$.

Third, the input $x_i$. It acts directly with $1/s$, through the variance with $2(x_i-\mu)/N$, and through the mean with $1/N$. Add the three effects and use $(x_i-\mu)/s=\hat x_i$:

```math
\frac{\partial L}{\partial x_i}=\frac{g_i}{s}-\frac{\hat x_i}{Ns}\sum_jg_j\hat x_j-\frac{1}{Ns}\sum_jg_j .
```

This is the formula of the text with $r=1/s$.

**Exercise 149.2.** With 64 layers, what checkpoint spacing minimises peak activation memory in the scheme of the laboratory, and what is the extra compute?

*Solution.* With one stored activation for every $k$ layers, the memory is about $64/k+k$. The best value is $k=\sqrt{64}=8$, which gives $8+8=16$ activations instead of 64. Every segment is computed forward a second time. If the backward pass costs twice as much as the forward pass, a normal step costs $1+2=3$ units and this one costs 4. That is 33 percent more.

**Exercise 149.3.** A weight tensor has values in $[-0.1,0.1]$ except one value of 8. Estimate the int8 symmetric quantisation step with and without the outlier, and propose two remedies.

*Solution.* With the outlier, $s=8/127=0.063$. The value $0.1$ is stored as $\mathrm{round}(0.1/0.063)=2$. So all normal weights use only the five integers from $-2$ to $2$, which is far too coarse. Without the outlier, $s=0.1/127=7.9\times10^{-4}$, and all 255 integers are used. The first remedy is one scale for each channel or small group, so the outlier affects only its own group. The second is to store the outlier separately in higher precision. One can also cut the range at a smaller maximum, chosen so that the total error is smallest. This makes the error of the outlier large, so it must be tested.

**Exercise 149.4.** Why is the KV-cache decoding step in the laboratory correct without a causal mask?

*Solution.* In step $t$ the cache contains the keys and values of the tokens $1$ to $t$. The later tokens do not exist yet, so nobody can look at them. For the newest query, attention to everything in the cache is already causal attention. The mask is needed again as soon as several tokens are processed in one step, for example when a prompt is read or when several draft tokens are checked.

**Exercise 149.5.** Show that the smoothed cross-entropy is minimised at $p=q$ and compute the minimum and the optimal logit gap for $K=1000$ and $\varepsilon=0.1$.

*Solution.* The loss is $H(q)+\mathrm{KL}(q\Vert p)$. The first part does not depend on $p$, and the second is at least zero, with equality only for $p=q$. So the minimum is at $p=q$ and has the value $H(q)$. For $K=1000$ and $\varepsilon=0.1$, each wrong class gets $0.1/1000=0.0001$, and the true class gets $0.9001$. The gap is $\log(0.9001/0.0001)=\log9001=9.11$. The minimum is $-0.9001\log0.9001-999\cdot0.0001\log0.0001=0.0947+0.9201=1.015$ nats. So with many classes the floor is higher, although $\varepsilon$ is the same.

**Exercise 149.6.** Derive the focal-loss gradient for a negative example ($y=0$, loss $`-p^\gamma\log(1-p)`$) and check that it reduces to $p$ at $\gamma=0$.

*Solution.* The loss is $-p^\gamma\log(1-p)$. The product rule gives the derivative with respect to $p$: $-\gamma p^{\gamma-1}\log(1-p)+p^\gamma/(1-p)$. Multiply by $dp/dz=p(1-p)$. The first part becomes $-\gamma p^\gamma(1-p)\log(1-p)$ and the second becomes $p^{\gamma+1}$. Take out $p^\gamma$: the result is $p^\gamma(p-\gamma(1-p)\log(1-p))$. At $\gamma=0$ this is $p$, which is prediction minus label for the label 0. For $\gamma=2$ and $p=0.5$ it is $0.25(0.5+0.6931)=0.2983$. This is the number for the positive label in the text with the opposite sign, as symmetry demands.

**Exercise 149.7.** Show that $\lvert m_t\rvert/\sqrt{v_t}$ for Adam (without bias correction) is bounded by $(1-\beta_1)/\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}$ when $\beta_1^2< \beta_2$, and evaluate it for $\beta_2=0.95$, a common choice for language models.

*Solution.* The text derives the bound with the Cauchy–Schwarz inequality: split each product $a_sg_s$ into $a_s/\sqrt{b_s}$ and $\sqrt{b_s}g_s$, and add the geometric series with the ratio $\beta_1^2/\beta_2$. Now insert $\beta_1=0.9$ and $\beta_2=0.95$. The ratio is $0.81/0.95=0.8526$. The bound is $0.1/\sqrt{0.05\cdot0.1474}=0.1/0.0858=1.165$. For $\beta_2=0.999$ it was $7.27$. A smaller $\beta_2$ lets the denominator react faster, so it can no longer fall far behind the numerator. The price is a noisier estimate of the squared gradient.

**Exercise 149.8.** For a scale-invariant weight under SGD with decoupled weight decay, show that the equilibrium squared norm satisfies $N^2=\eta c^2/(\lambda(2-\eta\lambda))$ and that the time to approach it is of order $1/(\eta\lambda)$ steps.

*Solution.* Write $N$ for the squared length and $f(N)=(1-\eta\lambda)^2N+\eta^2c^2/N$ for one step. At the balance point, $f(N^\ast)=N^\ast$. Multiply by $N^\ast$ and collect the terms: $(N^\ast)^2(1-(1-\eta\lambda)^2)=\eta^2c^2$. The bracket is $\eta\lambda(2-\eta\lambda)$. Divide by it and cancel one $\eta$ to get the formula.

For the time, start a little away from the balance point, at $N^\ast+d$. After one step the distance is about $f'(N^\ast)d$. The derivative is $f'(N)=(1-\eta\lambda)^2-\eta^2c^2/N^2$. At the balance point, the last term is $\eta\lambda(2-\eta\lambda)$, as we just saw. So $f'(N^\ast)=1-2\eta\lambda+\eta^2\lambda^2-2\eta\lambda+\eta^2\lambda^2$, which is about $1-4\eta\lambda$. The distance shrinks by this factor in each step, so it needs about $1/(4\eta\lambda)$ steps to fall to one third. For $\eta\lambda=0.001$ that is 250 steps. With the small learning rates of AdamW it can be many thousands.

**Exercise 149.9.** Show that for independent iterates ($a=0$) the EMA variance ratio is $(1-\beta)/(1+\beta)$, and compare with a uniform average of the last $W$ iterates with the same "effective window".

*Solution.* For independent values, the variance of a weighted sum is the sum of the squared weights times the variance. The weights are $(1-\beta)\beta^i$. Their squares add up to $(1-\beta)^2/(1-\beta^2)$. Since $1-\beta^2=(1-\beta)(1+\beta)$, this is $(1-\beta)/(1+\beta)$. A plain average of the last $W$ values has the ratio $1/W$. The two are equal for $W=(1+\beta)/(1-\beta)$. For $\beta=0.99$ that is $199$. People often say that this EMA "covers 100 steps". For the removal of noise it is as good as a plain average over 199 steps, because its old values still contribute a little.

### More practice, from easy to hard

Some of these exercises follow questions that are published as interview questions. Exercise 149.13 follows a [question on Adam with bias correction](https://prachub.com/interview-questions/adam-optimizer-with-bias-correction). Exercise 149.20 follows one that the page reports for a [machine-learning engineer interview at Amazon](https://prachub.com/interview-questions/implement-multi-head-attention-with-a-kv-cache-and-cached-grouped-query-attention). Exercise 149.22 follows one reported for a [software engineer interview at OpenAI](https://prachub.com/interview-questions/debug-a-small-transformer-language-model-then-add-kv-cache-decoding). We cannot check who really asked them. The wording, the numbers, the planted errors and all solutions here are ours.

**Exercise 149.10 (easy).** The Huber threshold is $\delta=2$. Compute the loss and the gradient for the errors $e=1$ and $e=-5$. Then compute binary cross-entropy and its gradient for the logit $z=0$ and the label 1.

*Solution.* For $e=1$ the error is inside the threshold, so the loss is $1/2=0.5$ and the gradient is $1$. For $e=-5$ the loss is $2(5-1)=8$ and the gradient is $-2$. The squared loss would give $12.5$ and $-5$. For $z=0$ the probability is $0.5$, the loss is $\log2=0.693$ and the gradient is $0.5-1=-0.5$.

**Exercise 149.11 (easy).** There are four classes and $\varepsilon=0.2$. Write down the smoothed target. Which loss does a model get that gives $0.25$ to every class? What is the smallest possible loss?

*Solution.* Every class gets $0.2/4=0.05$, and the true class gets $0.8+0.05=0.85$. For the uniform model every $-\log p_k$ is $\log4$. The target adds up to one, so the loss is $\log4=1.386$, the same as without smoothing. The smallest loss is the entropy of the target, $-0.85\log0.85-3\cdot0.05\log0.05=0.1381+0.4494=0.5875$. The loss can only move between these two numbers if the model is at least as good as guessing.

**Exercise 149.12 (easy to medium).** Clipping, accumulation and quantisation by hand. (a) Three tensors have the gradients $[2,1]$, $[2]$ and $[4]$. Clip the global norm at $2.5$. (b) A large batch is split into two small ones. The first has 3 real tokens with the mean loss 2, the second has 1 real token with the loss 6. What is the correct mean loss, and what does averaging the two means give? (c) Quantise $(1,-0.3,0.004)$ symmetrically to int8.

*Solution.* (a) The squares add up to $4+1+4+16=25$, so the norm is 5. Multiply everything by $2.5/5=0.5$. The results are $[1,0.5]$, $[1]$ and $[2]$.

(b) The total loss is $3\cdot2+6=12$ for 4 tokens, so the mean is $3$. The mean of the means is $4$, because the single token counts as much as three others. To be correct, let every small batch return the *sum* of its losses, and divide by the number of tokens of all small batches together.

(c) The scale is $1/127=0.00787$. Dividing by it gives $127$, $-38.1$ and $0.508$, so the integers are $127$, $-38$ and $1$. Read back, they are $1$, $-0.2992$ and $0.00787$. The relative error of the smallest number is almost 100 percent, although its absolute error is less than half a step. Uniform quantisation limits the absolute error, not the relative one.

**Exercise 149.13 (medium).** Write a class `Adam` in NumPy with the method `step(params, grads)`. It returns the new parameters. It must keep the state between calls, use bias correction and must not change its inputs. Name tests that would find common errors.

*Solution.* The state has three parts: both averages and the step counter. Increase the counter *before* the correction. Otherwise the first division is by $1-\beta^0=0$.

```python
class AdamStep:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.t, self.m, self.v = 0, None, None

    def step(self, params, grads):
        p, g = np.array(params, float), np.asarray(grads, float)
        if p.shape != g.shape:
            raise ValueError("params and grads must have the same shape")
        if self.m is None:
            self.m, self.v = np.zeros_like(p), np.zeros_like(p)
        elif self.m.shape != p.shape:
            raise ValueError("the shape changed between two steps")
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        return p - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

start = np.array([1.0, -2.0])
first = AdamStep(lr=0.1).step(start, [0.5, -4.0])
assert np.allclose(first, [0.9, -1.9]) and np.array_equal(start, [1.0, -2.0])
assert np.array_equal(AdamStep(lr=0.1).step(start, [0.0, 0.0]), start)
opt = AdamStep(lr=0.1)
one = opt.step([0.0], [1.0])
two = opt.step(one, [0.0])
print("second step with gradient zero moves by", round((one - two)[0], 4))
assert np.isclose((one - two)[0], 0.0670, atol=1e-4)
# many steps against PyTorch
r = np.random.default_rng(0)
x0, mine = r.normal(size=5), AdamStep(lr=0.01)
q, ours = torch.tensor(x0, requires_grad=True), x0
ref = torch.optim.Adam([q], lr=0.01)
for _ in range(50):
    g = r.normal(size=5)
    q.grad = torch.tensor(g); ref.step()
    ours = mine.step(ours, g)
assert np.allclose(ours, q.detach().numpy(), atol=1e-12)
```

Each test has a purpose. The first call must move each parameter by one learning rate against the sign of its gradient, although the two gradients differ by a factor of eight. This test fails without bias correction. The input array must be unchanged. A zero gradient in the first step must change nothing and must not cause a division by zero. After the gradients 1 and 0, the parameter still moves by $0.067$, because the first average remembers: $\hat m=0.09/0.19=0.474$ and $\hat v=0.000999/0.001999=0.4997$, so the step is $0.1\cdot0.474/0.707$. This test fails if the state is lost between two calls.

**Exercise 149.14 (medium).** A batch has two images and their two captions. The similarities are in the matrix with the rows $(0.8,0.2)$ and $(0.4,0.6)$, where row $i$ belongs to image $i$ and column $j$ to caption $j$. Compute the symmetric contrastive loss with the temperature $0.5$. Then write the function.

*Solution.* This loss, called InfoNCE, is ordinary softmax cross-entropy: each image must choose its own caption among all captions of the batch. Divide the similarities by $0.5$. The rows are $(1.6,0.4)$ and $(0.8,1.2)$. With two choices, the loss is $\log(1+e^{-\mathrm{gap}})$, where the gap is the right logit minus the wrong one. The gaps are $1.2$ and $0.4$, with the losses $0.2633$ and $0.5130$ and the mean $0.3881$. In the other direction, each caption chooses its image, so we read the columns. Both gaps are $0.8$, so the loss is $0.3711$. The symmetric loss is the average, $0.3796$.

```python
def info_nce(similarity, temperature):
    logits = np.asarray(similarity, float) / temperature
    def one_way(z):
        z = z - z.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -np.mean(np.diag(log_p))
    return one_way(logits), one_way(logits.T)

rows, cols = info_nce([[0.8, 0.2], [0.4, 0.6]], 0.5)
print("InfoNCE rows, columns, mean:", round(rows, 4), round(cols, 4), round((rows + cols) / 2, 4))
assert np.allclose([rows, cols], [0.3881, 0.3711], atol=1e-4)
```

A common error is to forget that two examples of the batch may belong together, for example two photos of the same product. Then a correct pair is treated as a negative. Chapter 25 discusses this loss.

**Exercise 149.15 (medium).** You want to fine-tune a model with 7 billion parameters in BF16 with AdamW. How much memory do weights, gradients and optimiser states need? How much do you need with LoRA adapters that have 20 million trainable parameters? What is missing in both numbers?

*Solution.* Full training needs 16 bytes per parameter, so $7\times10^9\cdot16=112$ GB. With LoRA the large weights are frozen. They need only their 2 bytes, which is $14$ GB, and have no gradients and no optimiser states. The adapters need $20\times10^6\cdot16=0.32$ GB. Together that is $14.3$ GB. In both cases the activations, the logits and the working memory of the program are missing. LoRA does not remove the activations, because the gradient must still flow back through the frozen layers. So a run with LoRA can still fail on long sequences, and then activation checkpointing helps.

**Exercise 149.16 (medium).** Two documents with the tokens $[a,b,c]$ and $[d,e]$ are packed into a row of length 6. Write down the positions, the allowed attention pairs of token $d$, and the targets of all six places. How many targets count?

*Solution.* The row is $a,b,c,d,e$ and one padding token. The positions are $0,1,2,0,1$; the position of the padding does not matter. The token $d$ may see only itself. With a normal causal mask it would also see $a$, $b$ and $c$. The targets are the next tokens: $b$, $c$, nothing, $e$, nothing, nothing. The third place has no target, because $d$ belongs to another document. So 3 targets count, and the loss is divided by 3, not by 6 or 5. If every document ends with an end-of-text token, that token would be an additional target.

**Exercise 149.17 (medium).** A model with 40 layers has 40 query heads of dimension 128. Compute the size of the key–value cache per token for 40, 8 and 1 key–value heads with 2 bytes per number. How many tokens fit into 40 GB?

*Solution.* The formula is $2\cdot40\cdot h\cdot128\cdot2=20{,}480h$ bytes for $h$ key–value heads. For 40 heads it is $819{,}200$ bytes, for 8 heads $163{,}840$, and for one head $20{,}480$. So 40 GB hold about $48{,}800$, $244{,}000$ or $1.95$ million tokens. With 8,000 tokens per conversation, that is 6, 30 or 244 conversations at the same time. The number of query heads does not appear in the formula, because queries are not stored.

**Exercise 149.18 (medium).** Implement dropout. Why are the values that remain divided by the probability of being kept? Dropout stands directly before a batch-normalisation layer. What goes wrong at inference?

*Solution.* Dropout sets each value to zero with the probability $p$. Let $q=1-p$ be the probability of keeping it. The average output is then $qx$, too small by the factor $q$. If we divide by $q$ during training, the average is $x$, and the layer can simply be removed at inference. This is called inverted dropout.

The average is right, but the average square is not. The output is $x/q$ with the probability $q$, so its average square is $q\cdot x^2/q^2=x^2/q$. For $x=2$ and $p=0.2$ the output is $2.5$ or $0$, and the average square is $5$ instead of $4$. A batch-normalisation layer behind it stores the larger variance in its running statistics. At inference dropout is off, the real variance is smaller, and the stored statistics do not fit. The usual solution is to place dropout after all batch-normalisation layers. The code is part of Exercise 149.23.

**Exercise 149.19 (medium to hard).** A model has two inputs that are always equal, so its prediction is $(w_1+w_2)x$. Only the sum matters, and the best sum is $0.64$. Training found $w=(0.30,0.34)$. Now the weights must be multiples of $0.5$. Show that simple rounding is bad, and improve it with the straight-through estimator.

*Solution.* Take $x=1$ and the loss $(q_1+q_2-0.64)^2$, where $q$ are the rounded weights. Rounding each weight separately gives $q=(0.5,0.5)$, because $0.30/0.5=0.6$ and $0.34/0.5=0.68$ both round to 1. The sum is 1 and the loss is $0.36^2=0.1296$. Both errors go in the same direction.

With the straight-through estimator, compute the loss with $q$, but give the gradient to $w$. The gradient is $2(1-0.64)=0.72$ for both weights. With the learning rate $0.05$, each weight falls by $0.036$. After step 1, $w=(0.264,0.304)$, and both still round to $0.5$. After step 2, $w=(0.228,0.268)$. Now the first weight rounds to 0, because $0.228/0.5=0.456$. So $q=(0,0.5)$, and the loss is $0.14^2=0.0196$.

```python
def quantise_aware(w, target=0.64, grid=0.5, lr=0.05, steps=12):
    w, history = np.array(w, float), []
    for _ in range(steps + 1):
        q = grid * np.round(w / grid)          # forward pass: rounded weights
        error = q.sum() - target
        history.append((error ** 2, q.copy(), w.copy()))
        w = w - lr * 2 * error                 # backward pass: pretend d q / d w = 1
    return history

history = quantise_aware([0.30, 0.34])
print("loss per step:", [round(h[0], 4) for h in history])
best = min(history, key=lambda h: h[0])
assert np.isclose(history[0][0], 0.1296) and np.allclose(history[1][2], [0.264, 0.304])
assert np.allclose(history[2][1], [0.0, 0.5]) and np.isclose(best[0], 0.0196)
# all four possible roundings to 0 or 0.5: nothing is better
assert np.isclose(min((a + b - 0.64) ** 2 for a in (0, .5) for b in (0, .5)), best[0])
```

If you print the loss of all steps, you see that it does not stay at the best value. The sum $0.5$ is a little too small, so the weights now rise again until one of them jumps back. The gradient is not a true gradient, so it does not become zero at the best rounded solution. In practice, keep the best model on validation data and lower the learning rate at the end.

**Exercise 149.20 (hard).** Implement grouped-query attention with a key–value cache. The function must accept one or several new tokens. Test that decoding with the cache is equal to the full computation, and that grouped-query attention is a special case of multi-head attention.

*Solution.* Let there be $h$ query heads and $g$ key–value heads, where $h$ is a multiple of $g$. The keys and values have the shape $(B,g,T,d)$ for the batch size $B$, the length $T$ and the head dimension $d$. Store them like this, and repeat each of them $h/g$ times only for the computation. The second point is the mask. If the cache already has $P$ tokens, the new token $i$ (counted from 0) may see the first $P+i+1$ places.

```python
class GroupedQueryAttention:
    def __init__(self, d_model, n_heads, n_kv, seed=0):
        if d_model % n_heads or n_heads % n_kv:
            raise ValueError("need d_model % n_heads == 0 and n_heads % n_kv == 0")
        r, self.h, self.g, self.d = np.random.default_rng(seed), n_heads, n_kv, d_model // n_heads
        self.Wq = r.normal(size=(d_model, n_heads * self.d)) / np.sqrt(d_model)
        self.Wk = r.normal(size=(d_model, n_kv * self.d)) / np.sqrt(d_model)
        self.Wv = r.normal(size=(d_model, n_kv * self.d)) / np.sqrt(d_model)
        self.Wo = r.normal(size=(n_heads * self.d, d_model)) / np.sqrt(d_model)

    def split(self, x, heads):
        return x.reshape(x.shape[0], x.shape[1], heads, self.d).transpose(0, 2, 1, 3)

    def __call__(self, x, cache=None):
        q = self.split(x @ self.Wq, self.h)
        k, v = self.split(x @ self.Wk, self.g), self.split(x @ self.Wv, self.g)
        past = 0
        if cache is not None:
            past = cache[0].shape[2]
            k, v = np.concatenate([cache[0], k], 2), np.concatenate([cache[1], v], 2)
        new_cache, T = (k, v), x.shape[1]
        k, v = np.repeat(k, self.h // self.g, 1), np.repeat(v, self.h // self.g, 1)
        scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.d)
        allowed = np.arange(past + T)[None, :] <= past + np.arange(T)[:, None]
        scores = np.where(allowed, scores, -np.inf)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        out = (weights @ v).transpose(0, 2, 1, 3).reshape(x.shape[0], T, -1)
        return out @ self.Wo, new_cache

x = np.random.default_rng(1).normal(size=(2, 7, 32))
for g in (1, 2, 4):
    layer = GroupedQueryAttention(32, 4, g)
    full, _ = layer(x)
    out, cache = layer(x[:, :3])                    # the prompt in one call
    pieces = [out]
    for a, b in ((3, 4), (4, 6), (6, 7)):           # then 1, 2 and 1 tokens
        out, cache = layer(x[:, a:b], cache)
        pieces.append(out)
    size = cache[0].nbytes + cache[1].nbytes
    assert np.allclose(np.concatenate(pieces, 1), full, atol=1e-12)
    assert size == 2 * 2 * g * 7 * 8 * 8            # k and v, batch, heads, tokens, d, bytes
    print("key-value heads", g, "cache bytes", size)

small, big = GroupedQueryAttention(32, 4, 2), GroupedQueryAttention(32, 4, 4)
big.Wq, big.Wo = small.Wq, small.Wo
double = lambda W: np.repeat(W.reshape(32, 2, 8), 2, axis=1).reshape(32, 32)
big.Wk, big.Wv = double(small.Wk), double(small.Wv)
assert np.allclose(small(x)[0], big(x)[0], atol=1e-12)
```

The piece with two tokens at once is important in the test. With one token per step, no mask is needed, so an error in the offset $P$ would not be seen. The last test copies each key and value matrix for the heads that share it. Then normal multi-head attention gives the same result. So grouped-query attention is multi-head attention with the condition that some matrices are equal.

*Typical follow-ups.* **Where do rotary embeddings go?** Rotate a key by its true position *before* storing it. The query uses its position $P+i$. **Prompts of different lengths?** Fill them up on the left, and hide the padding in the mask. Count positions from the first real token. **Sliding window?** Keep only the last $w$ keys in a ring buffer, and still count the true position for the rotation. **Why does it help decoding more than reading the prompt?** In decoding, each step reads the whole cache from memory for very little arithmetic, so a smaller cache makes it faster. For a prompt, the arithmetic of the matrix products is the main cost, and the number of key–value heads changes it only a little.

**Exercise 149.21 (hard).** A classifier for four classes does not learn. The program contains one or more of three errors: inputs and labels are shuffled separately, old gradients are not deleted, and softmax is applied before a loss that expects logits. Write one cheap test for each.

*Solution.* A good test isolates one part of the program and has an answer that you know in advance.

```python
import torch.nn.functional as TF
torch.manual_seed(0)
centres = torch.tensor([[2., 0.], [0., 2.], [-2., 0.], [0., -2.]])
labels = torch.arange(4).repeat(64)
inputs = centres[labels] + 0.3 * torch.randn(256, 2)

def batches(x, y, seed, bugs):
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=gen)
    other = torch.randperm(len(x), generator=gen) if "shuffle" in bugs else order
    for s in range(0, len(x), 32):
        yield x[order[s:s + 32]], y[other[s:s + 32]]

def loss_of(logits, y, bugs):
    return TF.cross_entropy(logits.softmax(-1) if "softmax" in bugs else logits, y)

def backward(model, x, y, bugs):
    if "zero_grad" not in bugs:
        model.zero_grad()
    loss = loss_of(model(x), y, bugs)
    loss.backward()
    return loss.item()

def pairs_are_kept(bugs):
    known = {(tuple(a.tolist()), int(b)) for a, b in zip(inputs, labels)}
    return all((tuple(a.tolist()), int(b)) in known
               for x, y in batches(inputs, labels, 0, bugs) for a, b in zip(x, y))

def gradient_is_fresh(bugs):
    torch.manual_seed(1); model = torch.nn.Linear(2, 4)
    backward(model, inputs[:32], labels[:32], bugs); first = model.weight.grad.clone()
    backward(model, inputs[:32], labels[:32], bugs)       # same batch, same weights
    return torch.allclose(first, model.weight.grad)

def sure_answer_costs_nothing(bugs):
    logits = 100.0 * torch.eye(4)
    return loss_of(logits, torch.arange(4), bugs).item() < 1e-3

tests = {"shuffle": pairs_are_kept, "zero_grad": gradient_is_fresh, "softmax": sure_answer_costs_nothing}
for name, test in tests.items():
    assert test(set()) and not test({name})                       # finds its own error ...
    assert all(test({other}) for other in tests if other != name)  # ... and only this one
floor = loss_of(100.0 * torch.eye(4), torch.arange(4), {"softmax"}).item()
print("smallest loss with softmax applied twice:", round(floor, 4))
assert np.isclose(floor, np.log(np.e + 3) - 1, atol=1e-5)

def train(bugs, epochs=20):
    torch.manual_seed(2); model = torch.nn.Linear(2, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for e in range(epochs):
        for x, y in batches(inputs, labels, e, bugs):
            backward(model, x, y, bugs); opt.step()
    with torch.no_grad():
        logits = model(inputs)
        return TF.cross_entropy(logits, labels).item(), (logits.argmax(1) == labels).float().mean().item()

for bugs in ([], ["shuffle"], ["zero_grad"], ["softmax"]):
    print(bugs, "loss %.3f accuracy %.2f" % train(set(bugs)))
```

**The pairs.** Compare each delivered pair with the original data. No model is needed. With real data, give each row a number and carry it through the loader.

**The gradient.** Run the backward pass twice with the same batch and unchanged weights. The gradient must be the same. Without `zero_grad` it is twice as large.

**The loss.** Give the loss a perfect and very sure answer. It must be almost zero. With softmax applied twice, the loss function receives $(1,0,0,0)$ instead of large logits. The smallest value is then $-\log\frac{e}{e+3}=\log(e+3)-1=0.744$. So a loss that stops at this number for four classes is a strong hint.

The last lines are a warning. We train the program with each error for 20 passes over the data. The correct program reaches the loss $0.081$ and classifies all examples correctly. With labels shuffled separately, the loss is $1.384$, almost exactly $\log4=1.386$, so nothing was learned. With softmax applied twice, a quarter of the examples stay wrong, although straight lines can separate the classes. But without `zero_grad`, all examples are correct and the loss is even lower. On this easy problem the old gradients act like a very strong momentum. On a harder problem the steps would grow until training becomes unstable. So a good final accuracy does not prove that the program is correct.

**Exercise 149.22 (hard).** A small Transformer language model gives bad results. It has a token embedding, a position embedding, two layers of causal attention with residual connections, and a function for the loss. Find the errors by testing properties, not by reading. Then add a key–value cache, and check that decoding with the cache gives the same text as decoding without it.

*Solution.* Ask what must be true for *every* correct model, even with random weights. Four properties cover most errors.

A later token must not change an earlier output. With all attention output matrices set to zero, a block must return its input, because of the residual connection. The model must know the order: if a sequence consists of one token repeated, the outputs at different places must differ, and only the position embedding can cause this. The loss at place $t$ must use token $t+1$: a model that always predicts the next token perfectly must have the loss zero.

Our program contains switches for four errors that we chose ourselves.

```python
class KVCache:
    def __init__(self, n_layers):
        self.data = [None] * n_layers
    def seq_len(self):
        return 0 if self.data[0] is None else self.data[0][0].shape[2]
    def update(self, layer, k, v):
        if self.data[layer] is not None:
            old_k, old_v = self.data[layer]
            k, v = torch.cat([old_k, k], 2), torch.cat([old_v, v], 2)
        self.data[layer] = (k, v)
        return k, v

class TinyLM(torch.nn.Module):
    def __init__(self, vocab=64, max_len=32, d=64, heads=4, layers=2, bugs=()):
        super().__init__()
        self.heads, self.max_len, self.bugs = heads, max_len, set(bugs)
        self.tok, self.pos = torch.nn.Embedding(vocab, d), torch.nn.Embedding(max_len, d)
        self.qkv = torch.nn.ModuleList(torch.nn.Linear(d, 3 * d, bias=False) for _ in range(layers))
        self.out = torch.nn.ModuleList(torch.nn.Linear(d, d, bias=False) for _ in range(layers))
        self.head = torch.nn.Linear(d, vocab, bias=False)

    def attention(self, i, x, cache):
        B, T, D = x.shape
        project, output = self.qkv[i], self.out[i]
        q, k, v = (a.view(B, T, self.heads, -1).transpose(1, 2) for a in project(x).chunk(3, -1))
        if cache is not None:
            k, v = cache.update(i, k, v)
        total = k.shape[2]
        scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        future = torch.arange(total) > torch.arange(total - T, total)[:, None]
        scores = scores.masked_fill(future, 0.0 if "mask" in self.bugs else float("-inf"))
        mixed = scores.softmax(-1) @ v
        return output(mixed.transpose(1, 2).reshape(B, T, D))

    def forward(self, ids, cache=None):
        past = 0 if cache is None else cache.seq_len()
        T = ids.shape[1]
        if past + T > self.max_len:
            raise ValueError("sequence is longer than the position table")
        place = torch.arange(past, past + T)
        x = self.tok(ids) + self.pos(place * 0 if "position" in self.bugs else place)
        for i in range(len(self.qkv)):
            y = self.attention(i, x, cache)
            x = y if "residual" in self.bugs else x + y
        return self.head(x)

def lm_loss(logits, ids, bugs=()):
    if "shift" in bugs:
        return TF.cross_entropy(logits.flatten(0, 1), ids.flatten())
    return TF.cross_entropy(logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten())

@torch.no_grad()
def check_causal(bugs):
    model, ids = make_model(bugs), torch.randint(64, (2, 10), generator=torch.Generator().manual_seed(3))
    changed = ids.clone(); changed[:, 6:] = (changed[:, 6:] + 1) % 64
    return torch.allclose(model(ids)[:, :6], model(changed)[:, :6], atol=1e-10)

@torch.no_grad()
def check_residual(bugs):
    model, ids = make_model(bugs), torch.arange(8)[None]
    for layer in model.out:
        layer.weight.zero_()
    place = torch.arange(8) * (0 if "position" in bugs else 1)
    return torch.allclose(model(ids), model.head(model.tok(ids) + model.pos(place)), atol=1e-10)

@torch.no_grad()
def check_order(bugs):
    logits = make_model(bugs)(torch.full((1, 6), 5))
    return not torch.allclose(logits[:, 0], logits[:, 3], atol=1e-6)

def check_shift(bugs):
    ids = torch.arange(10)[None]
    perfect = 50.0 * TF.one_hot((ids + 1) % 64, 64).double()
    return lm_loss(perfect, ids, bugs).item() < 1e-6

def make_model(bugs):
    torch.manual_seed(0)
    return TinyLM(bugs=bugs).double()

checks = {"mask": check_causal, "residual": check_residual, "position": check_order, "shift": check_shift}
for name, check in checks.items():
    result = [bug for bug in checks if not check({bug})]
    print("check for", name, "fails for", result)
    assert check(set()) and result == [name]

@torch.no_grad()
def generate_naive(model, ids, n):
    for _ in range(n):
        ids = torch.cat([ids, model(ids)[:, -1:].argmax(-1)], 1)
    return ids

@torch.no_grad()
def generate(model, ids, n):
    cache = KVCache(len(model.qkv))
    logits = model(ids, cache)                      # read the whole prompt once
    for step in range(n):
        new = logits[:, -1:].argmax(-1)
        ids = torch.cat([ids, new], 1)
        if step + 1 < n:
            logits = model(new, cache)              # then only the new token
    return ids

model = make_model(set())
prompt = torch.tensor([[1, 2, 3], [7, 8, 9]])
assert torch.equal(generate(model, prompt, 20), generate_naive(model, prompt, 20))
cache = KVCache(2)                                  # compare the logits, not only the text
steps = torch.cat([model(prompt[:, :2], cache), model(prompt[:, 2:], cache)], 1)
assert torch.allclose(steps, model(prompt), atol=1e-12)
try:
    generate(model, prompt, 40); raise AssertionError("expected an error")
except ValueError as e:
    print("too long:", e)
```

**The mask.** The error fills forbidden places with the score 0 instead of minus infinity. Softmax turns 0 into $e^0=1$, so the future still gets weight. The check changes only later tokens and compares the earlier outputs.

**The residual connection.** The error replaces the stream instead of adding to it. If the attention outputs are zero, a correct block returns its input, but the wrong one returns zero.

**The position.** The error gives every token position 0. Then a sequence of equal tokens has equal outputs everywhere: every query, key and value is the same, so the average of the values does not depend on the place.

**The shift.** The error compares the output at place $t$ with token $t$, which the model can already see. Training then looks wonderful, because the model only has to copy its input. This is the most dangerous of the four, since a very low loss looks like a success.

**The cache.** The position of a new token is the length of the cache, not 0. This is the most frequent error in this task. Compare logits and not only the generated text, because two slightly different programs can still choose the same tokens. With learned positions, the model cannot go beyond the end of its table, so raise an error. Do not drop old tokens silently.

*Typical follow-up.* How large is the cache? For batch size 1 it has $2\cdot2\cdot4\cdot32\cdot16=8{,}192$ numbers: key and value, layers, heads, places and head dimension. With 4 bytes each that is 32,768 bytes.

**Exercise 149.23 (hard).** A two-layer network uses dropout, and activation checkpointing computes the forward pass a second time. Show with a numerical derivative that the gradient is wrong if the second pass draws new random numbers, and repair it.

*Solution.* Save the state of the random generator before the segment, and restore it before the second pass.

```python
def dropout(x, p, rng):
    keep = rng.random(x.shape) >= p
    return x * keep / (1 - p), keep / (1 - p)

def segment(weights, x, p, rng):
    """Two layers: matrix, ReLU, dropout. Returns the output and what backward needs."""
    saved = []
    for W in weights:
        a = x @ W
        y, factor = dropout(np.maximum(a, 0), p, rng)
        saved.append((x, a, factor)); x = y
    return x, saved

def segment_backward(weights, saved, grad):
    grads = []
    for W, (x, a, factor) in zip(reversed(weights), reversed(saved)):
        grad = grad * factor * (a > 0)
        grads.append(x.T @ grad)
        grad = grad @ W.T
    return grads[::-1]

r = np.random.default_rng(0)
W = [r.normal(size=(6, 8)), r.normal(size=(8, 3))]
x, G = r.normal(size=(5, 6)), r.normal(size=(5, 3))       # the loss is sum(G * output)

def checkpointed(restore):
    rng = np.random.default_rng(42)
    state = rng.bit_generator.state                        # save the state first
    segment(W, x, 0.3, rng)                                # first pass: keep only x
    if restore:
        rng.bit_generator.state = state
    _, saved = segment(W, x, 0.3, rng)                     # second pass
    return segment_backward(W, saved, G)

def loss(weights):
    return np.sum(G * segment(weights, x, 0.3, np.random.default_rng(42))[0])

numeric = np.zeros_like(W[0])
for i in np.ndindex(W[0].shape):
    E = np.zeros_like(W[0]); E[i] = 1e-6
    numeric[i] = (loss([W[0] + E, W[1]]) - loss([W[0] - E, W[1]])) / 2e-6
good, bad = (np.abs(checkpointed(flag)[0] - numeric).max() for flag in (True, False))
print("largest gradient error: state restored %.1e, not restored %.2f" % (good, bad))
assert good < 1e-6 and bad > 0.1
kept = dropout(np.full(200000, 2.0), 0.2, np.random.default_rng(1))[0]
print("dropout mean %.3f, mean square %.3f" % (kept.mean(), np.mean(kept ** 2)))
assert abs(kept.mean() - 2) < 0.02 and abs(np.mean(kept ** 2) - 5) < 0.05
```

The wrong version causes no error message. It returns the gradient of a different random network from the one whose loss was computed. The size looks normal and training may still work, only worse. The same problem can appear with every layer that has a hidden state. For example, batch normalisation would update its running statistics twice.

**Exercise 149.24 (hard, discussion).** A colleague changed five things at once: BF16 instead of FP32, packing instead of padding, activation checkpointing, EMA, and a batch four times larger with a learning rate four times larger. Training is five times faster, but the final model is worse. How do you find the cause with as few long runs as possible?

*Solution.* First sort the changes by what they *should* do. Checkpointing must not change any number, apart from rounding. BF16 should change only small digits. Packing with the correct mask must give the same loss for each document. These three can be tested in minutes without training. Compare the gradients with and without checkpointing on one batch, with dropout switched on. Compare the loss in BF16 and FP32 for the same weights and data. Change one token in the first packed document and look for a change in the second.

EMA does not influence training, because the optimiser uses the raw weights. So evaluate the raw model. If it is good, the average is the problem.

What remains is the larger batch with the larger learning rate. This changes the training itself, so it needs real runs. There are also only a quarter as many steps for the same data, so the warmup, the decay of the schedule and the length of the EMA, all counted in steps, have changed their meaning. Packing changes the number of real tokens per batch as well, and with a loss averaged over tokens it changes the weight of long documents. So make one run with the old batch and learning rate and the other four changes. If it is good, tune the learning rate and the schedule for the large batch. Repeat the most important comparison with a second random seed, because a small difference between two single runs can be chance.

### Check the small calculations of this chapter

This block recomputes the numbers of the hand examples in the text and the exercises.

```python
def check_hand_numbers():
    L, E, S = np.log, np.exp, np.sqrt
    sig = lambda z: 1 / (1 + E(-z))
    near = lambda a, b, tol=6e-5: np.testing.assert_allclose(a, b, atol=tol, rtol=0)
    # losses
    near([sig(2), L(1 + E(-2)), sig(2) - 1], [.8808, .1269, -.1192])
    p = E([2., 1, 0]) / E([2., 1, 0]).sum(); t = np.array([.9 + .1 / 3, .1 / 3, .1 / 3])
    near(p, [.6652, .2447, .0900]); near([-L(p[0]), -(t * L(p)).sum()], [.4076, .5076]); near(p - t, [-.2681, .2114, .0567])
    near([-L(.9), -.01 * L(.9), -L(.1), -.81 * L(.1)], [.1054, .00105, 2.3026, 1.8651])
    risk = lambda q: -.9 * (1 - q) ** 2 * L(q) - .1 * q ** 2 * L(1 - q)
    near([risk(.9), risk(.694), .25 * (L(.5) - .5)], [.1875, .0878, -.2983])
    # normalisation
    x = np.array([1., 3, 5]); r = 1 / S(8 / 3); h = (x - 3) * r; u = np.array([2., 0, 0])
    g = r * (u - u.mean() - h * np.mean(u * h))
    near(h, [-1.2247, 0, 1.2247]); near(2 * h + 1, [-1.449, 1, 3.449], 6e-4); near(g, [.2041, -.4082, .2041]); near([g.sum(), g @ x], [0, 0])
    x = np.array([3., 4]); r = 1 / S(12.5); h = x * r; u = np.array([1., 0]); g = r * (u - h * np.mean(u * h))
    near(h, [.8485, 1.1314]); near(g, [.1810, -.1358]); near(g @ x, 0)
    # optimisers
    near([.1 / S(5), .1 * .2 / S(.004)], [.0447, .3162])
    near([.28 / .19, .004996 / .001999], [1.4737, 2.4992]); near(.1 * (.28 / .19) / S(.004996 / .001999), .0932)
    near([.1 / S(.001), .1 / S(.001 * (1 - .81 / .999)), .1 / S(.05 * (1 - .81 / .95))], [3.162, 7.270, 1.165], 6e-4)
    near([S(.1 / (.01 * 1.999)), (.1 / (.01 * 1.999)) ** .25, S(.002)], [2.2366, 1.4955, .0447]); near(.99 ** 100, .366, 6e-4)
    near((.01 * (1 + .891)) / (1.99 * (1 - .891)), .0872)
    # distillation, quantisation, embeddings
    for T, want in ((1, [.867, .117, .016]), (4, [.506, .307, .186])):
        q = E(np.array([4., 2, 0]) / T); near(q / q.sum(), want, 6e-4)
    u, v, n = np.array([1., 0]), np.array([.5, 1]), np.array([1., -1])
    near((sig(u @ v) - 1) * v + sig(u @ n) * n, [.542, -1.109], 6e-4)
    near([L(2), L(2) - L(5), 81 ** .75], [.6931, -.9163, 27])
    # padding and memory
    near([1 - 24 / 38, 1 - 24 / 26], [.368, .077], 6e-4); near([L(10), L(50000)], [2.30, 10.8], .03)
    near([16 * 7, 8 * 4096 * 128000 * 4 / 1e9, 1024 * 128000 * 4 / 1e9], [112, 16.8, .52], .03)
    near([8 * 32 * 4096 ** 2 * 2 / 1e9, 8 * 4096 * 256000 * 4 / 1e9, 1024 * 256000 * 4 / 1e9], [8.6, 33.6, 1.05], .05)
    near([2 * 80 * 8 * 128 * 2, 327680 * 256000 / 1e9], [327680, 83.9], .05)
    # exercises
    near([L(9001), -.9001 * L(.9001), -.0999 * L(1e-4)], [9.105, .0947, .9201], 6e-4)
    near([L(4), -.85 * L(.85), -.15 * L(.05)], [1.3863, .1381, .4494])
    near([127 * .3, 127 * .004, 38 / 127, 1 / 127], [38.1, .508, .2992, .00787], 6e-4)
    near([40e9 / 819200, 40e9 / 163840, 40e9 / 20480], [48828, 244141, 1953125], 1)
    near(-.91 * L(.91) - .09 * L(.01), .5003); near(L(91), 4.51, 2e-3)

check_hand_numbers(); print("all hand numbers agree")
```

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
