# Implementation laboratory: building and testing models from scratch

An interviewer gives you logits and labels and asks for cross-entropy and its gradient. The formula fits on one line. The implementation also has to keep probabilities finite, ignore padded tokens, and reduce over the examples that contributed to the loss. Start with a hand-computable batch and write down what each input and output represents. Then compare a little randomized case with a trusted implementation and check the boundaries where the two could disagree.

The examples here run in order. They start with numerical primitives, then use an explicit layer library to build a Transformer block, convolution, pooling and recurrence. Later labs implement small classical models and reinforcement-learning losses. Use the reference checks when changing the shape or the reduction. A forward result can agree while the backward pass still assigns a gradient to an input the loss should ignore.

## How to approach an implementation question

**Fix shapes first.** Before writing any arithmetic, write the shape of every input, parameter, intermediate, and output, with named dimensions: batch $B$, sequence length $T$, model width $D$, heads $h$, head width $d_h=D/h$, vocabulary $V$. Most bugs in tensor code are shape bugs that broadcasting hides. A $(B,1)$ array minus a $(B,)$ array is silently a $(B,B)$ array in NumPy and PyTorch.

**Choose the oracle before the implementation.** Decide how correctness will be shown: a finite-difference gradient check, a reference implementation (autograd in float64, a library function), a known closed-form answer, or an invariant (shift invariance of softmax, permutation equivariance of attention without positions, conservation of gradient mass in pooling, causality). An implementation without a test is a hypothesis.

**Stabilize by construction.** Exponentials and logarithms are computed in the forms derived below (subtract the maximum before exponentiating, use `log1p`, compute losses from logits), not patched with small constants afterwards.

**State complexity and memory.** For every component, know the time and memory in terms of the named dimensions. Attention costs $O(BT^2D)$ time and stores $O(BhT^2)$ probabilities for the backward pass; a decision tree's split search costs $O(dn\log n)$ per node when each feature is sorted once.

**Test in increasing scope.** Check each layer alone, then the composed model against a reference, then check that training on a tiny dataset drives the loss to near zero. A model that cannot memorize 32 examples has a bug, or a learning rate or initialization problem, and nothing larger should be trained until it can.

## Testing numerical code

### Finite differences and their error

The central difference approximates a derivative by $\hat f'(x)=\frac{f(x+h)-f(x-h)}{2h}$. Taylor expansion gives $f(x\pm h)=f(x)\pm hf'(x)+\frac{h^2}2f''(x)\pm\frac{h^3}6f'''(\xi_\pm)$, so the even terms cancel and the *truncation error* is about $\frac{h^2}6\vert f'''\vert$. The one-sided difference $\frac{f(x+h)-f(x)}h$ has error $\frac h2\vert f''\vert$, which is why the central form is used. Floating point adds a *round-off error*. Each evaluation of $f$ carries a relative error of about the machine epsilon $\varepsilon$ ($2.2\times10^{-16}$ in float64, $1.2\times10^{-7}$ in float32), so the numerator has an absolute error of about $\varepsilon\vert f\vert$, and dividing by $2h$ makes it $\varepsilon\vert f\vert/h$. The total error

```math
E(h)\approx\frac{h^2}6\vert f'''\vert+\frac{\varepsilon\vert f\vert}h
```

is minimized where its derivative vanishes, $\frac h3\vert f'''\vert=\varepsilon\vert f\vert/h^2$, that is at $h^\ast=(3\varepsilon\vert f\vert/\vert f'''\vert)^{1/3}\sim\varepsilon^{1/3}$, where the error is of order $\varepsilon^{2/3}$. In float64 this is $h^\ast\approx10^{-5}$ with an error near $10^{-11}$; in float32 it is $h^\ast\approx5\times10^{-3}$ with an error near $10^{-5}$. Two practical rules follow. Gradient checks are done in float64, since float32 cannot verify more than about four or five digits. And the step must not be made "as small as possible": in the laboratory below, the float64 error grows from $2\times10^{-11}$ at $h=10^{-6}$ to $2\times10^{-9}$ at $h=10^{-8}$, and the float32 error reaches 0.76 at $h=10^{-8}$.

**Relative error.** Gradients are compared with a scale-free measure, $\Vert g_a-g_n\Vert/(\Vert g_a\Vert+\Vert g_n\Vert)$, for the analytic gradient $g_a$ and the numerical one $g_n$ over a set of coordinates. In float64 a correct gradient typically gives $10^{-7}$ or less, and an error of $10^{-2}$ or more almost always means a bug. Comparing coordinates one at a time with a per-coordinate relative error inflates the error wherever both values are near zero, which is a common source of false alarms.

**Kinks.** For ReLU, max pooling, and absolute values, the function is not differentiable where an input sits exactly on a kink. If $x\pm h$ straddles a kink, the finite difference mixes two slopes and the check fails although the code is correct. Random inputs rarely land within $h$ of a kink, but integer-valued or quantized inputs can, which is why the pooling test below uses a reference implementation instead of finite differences.

**Other oracles.** PyTorch's autograd in float64 is an independent implementation of the chain rule and agrees with a correct manual backward pass to about $10^{-15}$. Library functions (scikit-learn, `F.conv2d`, `nn.LSTM`) provide reference forward passes. Invariants give tests that need no reference at all: softmax is unchanged by adding a constant to all logits; a causal model's output at position $t$ cannot depend on tokens after $t$; KV-cached decoding must equal a full forward pass; GAE with $\lambda=1$ must equal the Monte Carlo advantage. The gradient checker below evaluates a random subset of coordinates, since checking every coordinate of a large layer costs two forward passes each.

```python
import numpy as np, torch, torch.nn.functional as F, math, time
rng = np.random.default_rng(0)

# A1. Central-difference error versus step size: truncation O(h^2) against round-off O(eps/h).
def central(f, x, h): return (f(x + h) - f(x - h)) / (2 * h)
for dtype in (np.float64, np.float32):
    x0 = dtype(0.7); exact = np.cos(np.float64(x0)); eps = np.finfo(dtype).eps
    errs = {h: abs(float(central(np.sin, x0, dtype(h))) - exact) for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)}
    best = min(errs, key=errs.get)
    print(f"{np.dtype(dtype).name}: error by h " + ", ".join(f"{h:.0e}:{e:.1e}" for h, e in errs.items()) + f" | best h {best:.0e}, eps^(1/3) = {eps ** (1 / 3):.1e}")

# A2. A reusable gradient checker on a random subset of coordinates: relative error |a - n| / (|a| + |n|) over the subset.
def grad_check(f, grad, x, h=1e-6, n_coords=20):
    g = grad(x); idx = rng.choice(x.size, min(n_coords, x.size), replace=False); num = np.empty(len(idx))
    for k, i in enumerate(idx):
        e = np.zeros(x.size); e[i] = h; e = e.reshape(x.shape); num[k] = (f(x + e) - f(x - e)) / (2 * h)
    a = g.reshape(-1)[idx]; return np.linalg.norm(a - num) / max(np.linalg.norm(a) + np.linalg.norm(num), 1e-300)
```

The float64 row shows the $h^2$ regime (the error falls a hundredfold per tenfold decrease of $h$, from $1.3\times10^{-3}$ at $h=0.1$ to $1.3\times10^{-9}$ at $h=10^{-4}$), a minimum of $1.7\times10^{-11}$ at $h=10^{-5}$, close to $\varepsilon^{1/3}=6\times10^{-6}$, and the round-off regime below it. In float32 the minimum is at $h=10^{-2}$ ($\varepsilon^{1/3}=5\times10^{-3}$) with an error of $1.3\times10^{-5}$, and at $h=10^{-8}$ the estimate is wrong by 0.76, since $x\pm h$ round to nearly the same float.

### What a passing check establishes

A gradient check is a statistical test of the hypothesis "the analytic gradient is correct", and its power can be computed.

**Checking a subset of coordinates.** Suppose $m$ of the $n$ gradient entries are wrong (a bias gradient that is not summed over the batch, one mis-indexed head) and the check samples $k$ coordinates without replacement. It misses every wrong entry with probability $\binom{n-m}k/\binom nk\approx(1-m/n)^k$. With one wrong entry among $n=2000$ and $k=20$ coordinates the check passes a buggy gradient 99% of the time; for a layer with a million parameters, no affordable subset finds a single wrong bias. Coordinate checks are reliable only when bugs, if present, affect a large fraction of entries, which shape and broadcasting bugs often do and indexing bugs often do not.

**Checking random directions.** Compare the directional derivative $\langle g_a,v\rangle$ with $(f(x+hv)-f(x-hv))/(2h)$ for a random direction $v\sim\mathcal N(0,I_n)$, which costs two function evaluations whatever $n$ is. If the analytic gradient has error $e=g_a-\nabla f\ne0$, the discrepancy $\langle e,v\rangle$ is Gaussian with standard deviation $\Vert e\Vert$, so it is nonzero with probability one; a single wrong entry is detected because every coordinate contributes to every direction. Finite precision sets the tolerance: with the central difference of the previous section, the numerical directional derivative has error of order $\varepsilon^{2/3}$ relative to $\vert f\vert$, so the test detects errors with $\Vert e\Vert/\Vert\nabla f\Vert$ well above about $10^{-8}$ in float64 and reports nothing about smaller ones. The comparison is relative to $\Vert\nabla f\Vert$, which is why the relative-error measure above uses both gradients' norms. A few random directions are a stronger and cheaper test than many coordinates; a coordinate check remains useful for locating a bug once one is found.

**The complex step.** For a function that is real-analytic and implemented with operations that extend to complex arguments, $f(x+ih)=f(x)+ihf'(x)-\frac{h^2}2f''(x)+O(h^3)$, so $f'(x)=\mathrm{Im}f(x+ih)/h+O(h^2)$ with no subtraction of nearly equal numbers. The step can be taken as small as $10^{-20}$ and the derivative is accurate to machine precision (Squire and Trapp 1998; Martins, Sturdza and Alonso 2003). It fails for code that uses absolute values, comparisons or other non-analytic operations on the perturbed value, and for library kernels that do not accept complex inputs, which limits it to scalar reference computations in practice; forward-mode automatic differentiation (Chapter 2) provides the same exactness generally.

**What remains unproved.** A passing check at one point tests the gradient at that point. Branches not taken there (a ReLU that never switches sign, a padding mask that is all ones) are not tested, so test inputs should exercise every branch, and the rounding behaviour of the forward pass itself is a separate question, analysed in Chapter 6.

```python
# Laboratory: what a passing gradient check establishes. Subset checks, random-direction checks, complex step.
import numpy as np
gc_rng = np.random.default_rng(6001)
gc_n = 2000
gc_A = gc_rng.standard_normal((300, gc_n)) / np.sqrt(gc_n)
def gc_f(w): return np.sum(np.tanh(gc_A @ w))
def gc_grad(w, bug=None):
    g = gc_A.T @ (1 - np.tanh(gc_A @ w) ** 2)
    if bug is not None: g = g.copy(); g[bug] *= 1.05            # a 5% error in one coordinate (say, a bias term)
    return g
w0 = gc_rng.standard_normal(gc_n); h = 1e-5
def subset_check(g, k):
    idx = gc_rng.choice(gc_n, k, replace=False); num = np.empty(k)
    for j, i in enumerate(idx):
        e = np.zeros(gc_n); e[i] = h; num[j] = (gc_f(w0 + e) - gc_f(w0 - e)) / (2 * h)
    return np.max(np.abs(num - g[idx]) / (np.abs(num) + np.abs(g[idx]) + 1e-12)) > 1e-6
def direction_check(g, n_dir):
    for _ in range(n_dir):
        v = gc_rng.standard_normal(gc_n)
        num = (gc_f(w0 + h * v) - gc_f(w0 - h * v)) / (2 * h); ana = g @ v
        if abs(num - ana) / (abs(num) + abs(ana)) > 1e-7: return True
    return False
bug_g = gc_grad(w0, bug=17); ok_g = gc_grad(w0)
for k in (20, 200):
    det = np.mean([subset_check(bug_g, k) for _ in range(200)])
    print(f"subset check with k = {k:3d} coordinates: detection rate {det:.3f} (theory 1 - C(n-1,k)/C(n,k) = {k / gc_n:.3f}), cost {2 * k} evaluations")
det_dir = np.mean([direction_check(bug_g, 1) for _ in range(200)]); fa = np.mean([direction_check(ok_g, 1) for _ in range(200)])
rel_bug = 0.05 * abs(ok_g[17]) / np.linalg.norm(ok_g)
print(f"one random direction: detection rate {det_dir:.3f}, false alarms on the correct gradient {fa:.3f}, cost 2 evaluations; "
      f"relative size of the bug ||e||/||g|| = {rel_bug:.1e}")
# Complex step: f'(x) = Im f(x + ih)/h has no subtractive cancellation.
def cs_f(x): return np.exp(x) / np.sqrt(np.sin(x) ** 3 + np.cos(x) ** 3)
x0 = 1.5
def exact(x):
    s, c = np.sin(x), np.cos(x); D = s ** 3 + c ** 3
    return np.exp(x) / np.sqrt(D) - np.exp(x) * 1.5 * (s ** 2 * c - c ** 2 * s) / D ** 1.5
for hh in (1e-4, 1e-8, 1e-20):
    cs = np.imag(cs_f(x0 + 1j * hh)) / hh
    cd = (cs_f(x0 + hh) - cs_f(x0 - hh)) / (2 * hh) if hh > 1e-12 else float("nan")
    print(f"h = {hh:.0e}: complex-step error {abs(cs - exact(x0)) / abs(exact(x0)):.1e}, central-difference error {abs(cd - exact(x0)) / abs(exact(x0)):.1e}")
```

With one entry of a 2,000-dimensional gradient wrong by 5% (relative size $6.9\times10^{-4}$ of the gradient norm), a 20-coordinate check never detected it in 200 trials and a 200-coordinate check detected it in 13% (theory 1% and 10%), at a cost of 40 and 400 evaluations; a single random direction, at a cost of 2 evaluations, detected it in every trial and raised no false alarm on the correct gradient. The complex-step derivative had relative error $1.3\times10^{-8}$ at $h=10^{-4}$ (truncation), 0 at $h=10^{-8}$ and $2.2\times10^{-16}$ at $h=10^{-20}$, where a central difference cannot even be formed.

## Numerically stable primitives

**Log-sum-exp.** For logits $z\in\mathbb{R}^V$, $\log\sum_je^{z_j}$ overflows when some $z_j\gtrsim710$ in float64 (89 in float32) and underflows to $\log0=-\infty$ when all are very negative. With $m=\max_jz_j$,

```math
\log\sum_je^{z_j}=m+\log\sum_je^{z_j-m},
```

an identity, since $e^{z_j}=e^me^{z_j-m}$. Now every exponent is at most 0, the largest term is exactly 1, and the sum lies in $[1,V]$, so neither overflow nor $\log0$ can occur. For log-softmax, subtract $m$ first and keep the result in that coordinate system: $`\mathop{\mathrm{logsoftmax}}\nolimits (z)_j=(z_j-m)-\log\sum_k e^{z_k-m}`$. Forming the full log-sum-exp and then subtracting it from a very large $z_j$ can lose the small logarithm to rounding. Two equal logits of $10^{16}$ in float64 should each yield $-\log2$, even though $10^{16}+\log2$ rounds back to $10^{16}$. Computing the probability and then taking its logarithm also loses very small probabilities to underflow.

**Softmax cross-entropy and its gradient.** For one example with label $y$, $\ell=-z_y+\mathrm{LSE}(z)$. Since $\partial\thinspace \mathrm{LSE}/\partial z_j=e^{z_j}/\sum_ke^{z_k}=p_j$,

```math
\frac{\partial\ell}{\partial z_j}=p_j-\mathbb{1}[j=y],
```

the most important gradient in classification. It needs no Jacobian of the softmax, it is bounded in $[-1,1]$, and for a batch mean it is divided by the batch size. Gradients with respect to a temperature follow from the same rule: for $\ell(\tau)=\log p_y(z/\tau)=z_y/\tau-\mathrm{LSE}(z/\tau)$, $`\frac{d\ell}{d\tau}=-\frac{z_y}{\tau^2}+\sum_jp_j\frac{z_j}{\tau^2}=-\frac{z_y-\mathbb{E}_p[z]}{\tau^2}`$.

**Binary cross-entropy from logits.** With $\sigma(z)=1/(1+e^{-z})$, the loss $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$ simplifies, using $\log\sigma(z)=-\log(1+e^{-z})$ and $\log(1-\sigma(z))=-z-\log(1+e^{-z})$, to $\ell=(1-y)z+\log(1+e^{-z})$. For negative $z$, $e^{-z}$ overflows, so the form is rewritten with $\log(1+e^{-z})=\max(-z,0)+\log(1+e^{-\vert z\vert})$, which gives

```math
\ell(z,y)=\max(z,0)-zy+\log\big(1+e^{-\vert z\vert}\big),
```

computed with `log1p`. This is the formula behind `binary_cross_entropy_with_logits`. The sigmoid itself is computed as $1/(1+e^{-z})$ for $z\ge0$ and $e^z/(1+e^z)$ for $z<0$, so that no exponential of a large positive number is formed.

### Normalize a vocabulary split across shards

When vocabulary columns are split across devices, a softmax still normalizes across the whole row. Suppose shard $r$ holds the finite logits $z_{rj}$ for its available classes. First compute the maximum of the local maxima, $m=\max_r\max_j z_{rj}$. Then each shard contributes $d_r=\sum_j e^{z_{rj}-m}$ to the global denominator $d=\sum_r d_r$. The maximum reduction aligns the shifts used in the sums. If the target label lies on shard $r^\ast$, the loss is

```math
\ell=\log d-(z_{r^\ast y}-m).
```

A shard that has no allowed classes contributes zero to $d$. It does not need to subtract a local maximum of $-\infty$. The entire supervised row must contain an allowed target. If a row is ignored, omit it from the count and give it zero input gradient, even if it has no valid classes. If every row is ignored, the example below defines zero loss and zero gradient; training code still needs to decide whether to skip an optimizer step that might apply weight decay or momentum.

The gradient on each shard for a supervised row is $e^{z_{rj}-m}/d$ on allowed classes, less one on the target column. Divide it by the number of supervised rows for a batch mean. For logits $(1000,999)$ on one shard and $(998)$ on another, target 998 gives loss $2+\log(1+e^{-1}+e^{-2})$. Averaging local softmax probabilities would give a different result. Their denominators refer to different parts of the vocabulary. If each device has positive local mass but storing all logits together is expensive, only the maximum, normalizer and target contribution need to be exchanged for this calculation.

**Least squares: why not the normal equations.** The solution of $\min_w\Vert Aw-b\Vert^2$ satisfies $A^\top Aw=A^\top b$, but forming $A^\top A$ squares the condition number: if $A=U\Sigma V^\top$, then $A^\top A=V\Sigma^2V^\top$ and $\kappa(A^\top A)=\kappa(A)^2$. A backward-stable solver then has relative error of order $\kappa(A)^2\varepsilon$, against $\kappa(A)\varepsilon$ for QR ($A=QR$, solve $Rw=Q^\top b$) or the SVD (Chapter 1). With $\kappa(A)=10^7$ in float64, the normal equations keep about two digits.

```python
# B1. Stable primitives.
def logsumexp(z, axis=-1):
    m = z.max(axis=axis, keepdims=True); return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)
def log_softmax(z):
    shifted = z - z.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
def softmax(z): e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)
def softmax_ce(z, y):                                     # mean cross-entropy and its gradient p - onehot, divided by batch
    p = softmax(z); n = len(y); loss = -log_softmax(z)[np.arange(n), y].mean()
    g = p.copy(); g[np.arange(n), y] -= 1; return loss, g / n
def bce_with_logits(z, y): return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
def sigmoid(z): return np.where(z >= 0, 1 / (1 + np.exp(-np.where(z >= 0, z, 0))), np.exp(np.where(z < 0, z, 0)) / (1 + np.exp(np.where(z < 0, z, 0))))
z = np.array([[1000., 0., -1000.], [-1e4, -1e4 + 1, -1e4 + 2]])
with np.errstate(all="ignore"): naive = np.log(np.exp(z) / np.exp(z).sum(-1, keepdims=True))
print("naive log-softmax of extreme logits:", naive.round(3).tolist())
print("stable log-softmax:                 ", log_softmax(z).round(3).tolist())
print("shift invariance |lse(z+c) - lse(z) - c| =", abs(logsumexp(z[1] + 123.4) - logsumexp(z[1]) - 123.4))
zz = np.array([-800., -30., 0., 30., 800.]); yy = np.array([1., 1., 0., 0., 0.])
with np.errstate(all="ignore"): naive_bce = -(yy * np.log(1 / (1 + np.exp(-zz))) + (1 - yy) * np.log(1 - 1 / (1 + np.exp(-zz))))
print("BCE naive:", naive_bce.round(4).tolist(), "| stable:", bce_with_logits(zz, yy).round(4).tolist(),
      "| torch:", F.binary_cross_entropy_with_logits(torch.tensor(zz), torch.tensor(yy), reduction="none").numpy().round(4).tolist())
print("sigmoid(+-800):", sigmoid(np.array([-800., 800.])).tolist())
Z = rng.normal(size=(8, 5)); Y = rng.integers(0, 5, 8)
print(f"softmax-CE gradient check, relative error {grad_check(lambda q: softmax_ce(q, Y)[0], lambda q: softmax_ce(q, Y)[1], Z):.1e}")
np.testing.assert_allclose(log_softmax(np.array([1e16, 1e16])), -np.log(2.))
Tz = rng.normal(size=5); tau = 0.7                         # gradient with respect to a temperature: d/dtau of log p_y(z / tau)
lp = lambda t: log_softmax(Tz / t)[2]; p_ = softmax(Tz / tau)
print(f"temperature gradient: analytic {-(Tz[2] - p_ @ Tz) / tau ** 2:.6f}, numeric {(lp(tau + 1e-6) - lp(tau - 1e-6)) / 2e-6:.6f}")

# B2. Least squares: normal equations square the condition number; QR / lstsq do not.
for kappa in (1e2, 1e5, 1e7):
    n, d = 200, 10; U, _ = np.linalg.qr(rng.normal(size=(n, d))); V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = U @ np.diag(np.logspace(0, -np.log10(kappa), d)) @ V.T; w_true = rng.normal(size=d); b = A @ w_true
    w_ne = np.linalg.solve(A.T @ A, A.T @ b); Q, R = np.linalg.qr(A); w_qr = np.linalg.solve(R, Q.T @ b)
    rel = lambda w: np.linalg.norm(w - w_true) / np.linalg.norm(w_true)
    print(f"cond(A) = {np.linalg.cond(A):.0e}: relative error normal equations {rel(w_ne):.1e}, QR {rel(w_qr):.1e}, lstsq {rel(np.linalg.lstsq(A, b, rcond=None)[0]):.1e}")
```

The naive log-softmax of the logits $(1000,0,-1000)$ returns `nan` and $-\infty$, and for $(-10^4,-10^4+1,-10^4+2)$ every entry is `nan` (all exponentials underflow to 0, and $0/0$ follows); the stable version returns $(0,-1000,-2000)$ and $(-2.408,-1.408,-0.408)$. Naive binary cross-entropy returns $\infty$ at logits $\pm800$, where the correct value is 800, and 30.001 instead of 30.000 at logit 30, where $1-\sigma(30)$ has lost all its digits. The stable formula agrees with PyTorch. The softmax cross-entropy gradient passed the finite-difference check with relative error $7\times10^{-10}$, and the temperature derivative matched to six digits. For least squares, the relative error of the normal equations grew as $\kappa^2\varepsilon$: $10^{-12}$, $7\times10^{-7}$, and $4.5\times10^{-3}$ at condition numbers $10^2$, $10^5$, and $10^7$, while QR and `lstsq` stayed between $10^{-16}$ and $10^{-11}$.

### Laboratory: sharded cross-entropy with masked classes

This local reference simulates the reductions using arrays. A label of `-1` means an ignored row. The three arrays can have different numbers of columns. The implementation uses `-inf` for masked logits and assumes the usable logits are finite. It compares with autograd on the concatenated vocabulary.

```python
def sharded_cross_entropy(shards, targets):
    gradients = [np.zeros_like(logits) for logits in shards]
    kept = targets != -1
    count = int(kept.sum())
    if count == 0:
        return 0., gradients

    widths = [logits.shape[1] for logits in shards]
    offsets = np.r_[0, np.cumsum(widths)]
    labels = targets[kept]
    if np.any((labels < 0) | (labels >= offsets[-1])):
        raise ValueError("target index outside the vocabulary")

    active = [logits[kept] for logits in shards]
    maxima = np.maximum.reduce([logits.max(axis=-1) for logits in active])
    if not np.isfinite(maxima).all():
        raise ValueError("a supervised row must have a finite maximum")

    shifted = [logits - maxima[:, None] for logits in active]
    masses = [np.exp(logits) for logits in shifted]
    denom = sum(mass.sum(axis=-1) for mass in masses)
    loss = np.log(denom)
    for index, (local, mass) in enumerate(zip(shifted, masses)):
        local_grad = mass / denom[:, None]
        rows = np.flatnonzero((labels >= offsets[index]) & (labels < offsets[index + 1]))
        cols = labels[rows] - offsets[index]
        target_scores = local[rows, cols]
        if not np.isfinite(target_scores).all():
            raise ValueError("a supervised target is masked")
        loss[rows] -= target_scores
        local_grad[rows, cols] -= 1.
        gradients[index][kept] = local_grad / count
    return loss.mean(), gradients

shards = [
    np.array([[1000., 999.], [-np.inf, -np.inf], [-np.inf, -np.inf]]),
    np.array([[998.], [-np.inf], [1e16]]),
    np.array([[-np.inf], [-np.inf], [1e16]]),
]
targets = np.array([2, -1, 3])
loss, gradients = sharded_cross_entropy(shards, targets)
joined = np.concatenate(shards, axis=-1)[targets != -1]
oracle = torch.tensor(joined, requires_grad=True)
oracle_loss = F.cross_entropy(oracle, torch.tensor(targets[targets != -1]))
oracle_loss.backward()
np.testing.assert_allclose(loss, oracle_loss.item())
full_grad = np.concatenate(gradients, axis=-1)
np.testing.assert_allclose(full_grad[targets != -1], oracle.grad.numpy(), atol=1e-14)
np.testing.assert_array_equal(full_grad[1], np.zeros(4))
empty_loss, empty_gradients = sharded_cross_entropy(shards, np.full(3, -1))
assert empty_loss == 0 and not any(np.any(gradient) for gradient in empty_gradients)
try:
    sharded_cross_entropy(shards, np.array([3, -1, 3]))
except ValueError as error:
    assert str(error) == "a supervised target is masked"
else:
    raise AssertionError("a masked target should fail")
print("Sharded loss and gradients match the joined vocabulary.")
```

## A layer library with explicit backward passes

Each layer stores what its backward pass needs during the forward pass and implements `backward(g)`, which receives $g=\partial L/\partial\thinspace \mathrm{output}$, accumulates parameter gradients, and returns $\partial L/\partial\thinspace \mathrm{input}$. This is reverse-mode differentiation organized by layer (Chapter 2).

**Linear.** For $Y=XW+b$ with $X\in\mathbb{R}^{N\times d_{\mathrm{in}}}$, the gradients are $\partial L/\partial W=X^\top G$, $\partial L/\partial b=\sum_nG_n$, and $\partial L/\partial X=GW^\top$, where $G=\partial L/\partial Y$. Each follows from $\partial Y_{nk}/\partial W_{ik}=X_{ni}$. A shape check confirms them: $X^\top G$ is $d_{\mathrm{in}}\times d_{\mathrm{out}}$, like $W$. For inputs with extra leading dimensions, such as $(B,T,D)$, the leading dimensions are flattened for the parameter gradients.

**GELU.** The tanh approximation is $\mathrm{GELU}(x)=\frac x2(1+t)$ with $t=\tanh(c(x+0.044715x^3))$ and $c=\sqrt{2/\pi}$. Its derivative is $\frac12(1+t)+\frac x2(1-t^2)\thinspace c\thinspace (1+3\cdot0.044715x^2)$.

**LayerNorm.** For one row $x\in\mathbb{R}^D$, $\mu=\frac1D\sum_ix_i$, $\sigma^2=\frac1D\sum_i(x_i-\mu)^2$, $r=(\sigma^2+\epsilon)^{-1/2}$, $\hat x=(x-\mu)r$, and $y=\gamma\odot\hat x+\beta$. The parameter gradients are $\partial L/\partial\gamma=\sum g\odot\hat x$ and $\partial L/\partial\beta=\sum g$, summed over rows. For the input, let $u=\gamma\odot g$ be the gradient with respect to $\hat x$. Then $\hat x_j$ depends on $x_i$ directly and through $\mu$ and $r$:

```math
\frac{\partial\hat x_j}{\partial x_i}=r\Big(\delta_{ij}-\frac1D\Big)+(x_j-\mu)\frac{\partial r}{\partial x_i},\qquad\frac{\partial r}{\partial x_i}=-\frac{r^3}{D}(x_i-\mu)=-\frac{r^2}D\hat x_i,
```

where the second formula uses $\partial\sigma^2/\partial x_i=\frac2D(x_i-\mu)$ (the term through $\mu$ vanishes because deviations sum to zero). Contracting with $u$,

```math
\frac{\partial L}{\partial x_i}=\sum_ju_j\frac{\partial\hat x_j}{\partial x_i}=r\Big(u_i-\frac1D\sum_ju_j-\hat x_i\cdot\frac1D\sum_ju_j\hat x_j\Big).
```

The two subtracted terms are the "correction terms" that interviewers ask about. The first removes the component of $u$ along the all-ones direction, because a shift of all inputs leaves $\hat x$ unchanged. The second removes the component along $\hat x$, because a rescaling of the centred input leaves $\hat x$ unchanged. The input gradient is $r$ times the projection of $u$ onto the subspace orthogonal to both.

**Residual connections and dropout.** For $y=x+f(x)$, the backward pass returns $g+f'(x)^\top g$: the identity path adds $g$ unchanged, which is why deep residual networks keep gradient flow (Chapter 13). Inverted dropout multiplies by a mask $m_i/(1-p)$ with $m_i\sim\mathrm{Bernoulli}(1-p)$ during training, so that $\mathbb{E}[\text{output}]=x$ and inference needs no rescaling. The backward pass multiplies by the same mask.

**AdamW with bias correction.** Adam keeps $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, starting from zero (Chapter 5). Unrolling, $m_t=(1-\beta_1)\sum_{s=1}^t\beta_1^{t-s}g_s$. If the gradients have a constant mean $\bar g$, then $\mathbb{E}[m_t]=(1-\beta_1)\bar g\sum_{s=1}^t\beta_1^{t-s}=(1-\beta_1^t)\bar g$, so $m_t$ is biased toward zero early on, by a factor of 0.1 at $t=1$ with $\beta_1=0.9$. Dividing by $1-\beta_1^t$ removes the bias, and likewise for $v_t$ with $\beta_2$. Without correction, the first steps of Adam would use $m_1/\sqrt{v_1}=0.1g_1/(\sqrt{0.001}\vert g_1\vert)\approx3.2\thinspace \mathrm{sign}(g_1)$, several times the intended step. Decoupled weight decay subtracts $\eta\lambda w$ outside the adaptive scaling, so that decay is not divided by $\sqrt{\hat v}$ as an L2 term in the gradient would be.

**Global-norm clipping.** If $\Vert g\Vert_2=\sqrt{\sum_\text{all params}\Vert g_p\Vert^2}$ exceeds a threshold $c$, every gradient is multiplied by $c/\Vert g\Vert$. This preserves the direction of the full gradient, unlike per-element clipping, and it bounds the step when a rare batch produces a huge gradient. It addresses exploding gradients, not vanishing ones.

```python
# C. A minimal NumPy layer library with explicit backward passes.
class Layer:
    def params(self): return []                               # list of (array, grad) pairs, updated in place
class Linear(Layer):
    def __init__(self, n_in, n_out, init="he", rng=rng):
        std = {"he": math.sqrt(2 / n_in), "xavier": math.sqrt(2 / (n_in + n_out)), "zero": 0.0, "const": 0.0}[init]
        self.W = rng.normal(0, 1, (n_in, n_out)) * std + (0.05 if init == "const" else 0.0); self.b = np.zeros(n_out); self.dW = np.zeros_like(self.W); self.db = np.zeros_like(self.b)
    def forward(self, x): self.x = x; return x @ self.W + self.b
    def backward(self, g):
        x2, g2 = self.x.reshape(-1, self.x.shape[-1]), g.reshape(-1, g.shape[-1])
        self.dW += x2.T @ g2; self.db += g2.sum(0); return g @ self.W.T
    def params(self): return [(self.W, self.dW), (self.b, self.db)]
class ReLU(Layer):
    def forward(self, x): self.m = x > 0; return x * self.m
    def backward(self, g): return g * self.m
class GELU(Layer):                                            # tanh approximation, as in GPT-2
    c = math.sqrt(2 / math.pi)
    def forward(self, x): self.x = x; self.t = np.tanh(self.c * (x + 0.044715 * x ** 3)); return 0.5 * x * (1 + self.t)
    def backward(self, g):
        x, t = self.x, self.t; return g * (0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * self.c * (1 + 3 * 0.044715 * x ** 2))
class LayerNorm(Layer):
    def __init__(self, d, eps=1e-5): self.g, self.b, self.eps = np.ones(d), np.zeros(d), eps; self.dg, self.db = np.zeros(d), np.zeros(d)
    def forward(self, x):
        mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True); self.rstd = 1 / np.sqrt(var + self.eps)
        self.xh = (x - mu) * self.rstd; return self.g * self.xh + self.b
    def backward(self, gy):
        d = gy.shape[-1]; self.dg += (gy * self.xh).reshape(-1, d).sum(0); self.db += gy.reshape(-1, d).sum(0)
        gx = gy * self.g                                        # gradient w.r.t. normalized input; two mean corrections follow
        return self.rstd * (gx - gx.mean(-1, keepdims=True) - self.xh * (gx * self.xh).mean(-1, keepdims=True))
    def params(self): return [(self.g, self.dg), (self.b, self.db)]
class Dropout(Layer):
    def __init__(self, p, rng=rng): self.p, self.rng, self.training = p, rng, True
    def forward(self, x):
        if not self.training or self.p == 0: self.m = 1.0; return x
        self.m = (self.rng.random(x.shape) >= self.p) / (1 - self.p); return x * self.m
    def backward(self, g): return g * self.m
class Seq(Layer):
    def __init__(self, *layers): self.layers = list(layers)
    def forward(self, x):
        for l in self.layers: x = l.forward(x)
        return x
    def backward(self, g):
        for l in reversed(self.layers): g = l.backward(g)
        return g
    def params(self): return [p for l in self.layers for p in l.params()]
class Residual(Layer):                                        # x + f(x): the gradient of the skip path is added
    def __init__(self, f): self.f = f
    def forward(self, x): return x + self.f.forward(x)
    def backward(self, g): return g + self.f.backward(g)
    def params(self): return self.f.params()
class AdamW:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.eps, self.wd, self.t = params, lr, b1, b2, eps, wd, 0
        self.m = [np.zeros_like(w) for w, _ in params]; self.v = [np.zeros_like(w) for w, _ in params]
    def zero_grad(self):
        for _, g in self.p: g[...] = 0
    def clip(self, max_norm):                                  # global-norm clipping; returns the norm before clipping
        norm = math.sqrt(sum(float((g ** 2).sum()) for _, g in self.p))
        if norm > max_norm:
            for _, g in self.p: g *= max_norm / (norm + 1e-12)
        return norm
    def step(self):
        self.t += 1
        for (w, g), m, v in zip(self.p, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g; v[...] = self.b2 * v + (1 - self.b2) * g ** 2
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)   # bias correction for the zero initialization
            w -= self.lr * (mh / (np.sqrt(vh) + self.eps) + self.wd * w)         # decoupled weight decay

def layer_grad_check(layer, x):                               # check input and parameter gradients through L = sum(R * layer(x))
    R = rng.normal(size=layer.forward(x).shape)
    def loss_x(xx): return float((R * layer.forward(xx)).sum())
    def grad_x(xx):
        for _, g in layer.params(): g[...] = 0
        layer.forward(xx); return layer.backward(R)
    errs = [grad_check(loss_x, grad_x, x)]
    for w, g in layer.params():
        for _, gg in layer.params(): gg[...] = 0
        layer.forward(x); layer.backward(R); ga = g.copy(); w0 = w.copy()
        def loss_w(ww): w[...] = ww; return float((R * layer.forward(x)).sum())
        errs.append(grad_check(loss_w, lambda ww: ga, w0)); w[...] = w0
    return max(errs)
D = 16; xb = rng.normal(size=(4, 3, D))
for name, layer in [("Linear", Linear(D, 8)), ("GELU", GELU()), ("LayerNorm", LayerNorm(D)),
                    ("Residual(LN, Linear, GELU, Linear)", Residual(Seq(LayerNorm(D), Linear(D, 32), GELU(), Linear(32, D))))]:
    if isinstance(layer, LayerNorm): layer.g = rng.normal(size=D); layer.b = rng.normal(size=D)
    print(f"gradient check {name:36s}: max relative error {layer_grad_check(layer, xb):.1e}")

# C2. Train a residual MLP on digits; compare one step's gradients with PyTorch on identical weights.
from sklearn.datasets import load_digits
Xd, yd = load_digits(return_X_y=True); Xd = Xd / 16.0; pm = rng.permutation(len(yd)); trn, tst = pm[:1400], pm[1400:]
def make_mlp(init="he", width=64, depth=2):
    blocks = [Residual(Seq(LayerNorm(width), Linear(width, 4 * width, init), GELU(), Linear(4 * width, width, init))) for _ in range(depth)]
    return Seq(Linear(64, width, init), *blocks, LayerNorm(width), Linear(width, 10, init))
net = make_mlp(); opt = AdamW(net.params(), lr=2e-3, wd=1e-4)
import torch.nn as nn
def to_torch(net):                                            # a torch model built from the same arrays, for an oracle gradient
    ps = [torch.tensor(w, requires_grad=True) for w, _ in net.params()]
    def fwd(x):
        it = iter(ps)
        def lin(h): W, b = next(it), next(it); return h @ W + b
        def ln(h): g, b = next(it), next(it); return F.layer_norm(h, (h.shape[-1],), g, b, 1e-5)
        h = lin(x)
        for _ in range(2): h = h + lin(F.gelu(lin(ln(h)), approximate="tanh"))
        return lin(ln(h))
    return ps, fwd
xb, ybt = Xd[trn[:64]], yd[trn[:64]]
opt.zero_grad(); loss, g = softmax_ce(net.forward(xb), ybt); net.backward(g)
ps, fwd = to_torch(net); lt = F.cross_entropy(fwd(torch.tensor(xb)), torch.tensor(ybt)); lt.backward()
print(f"loss NumPy {loss:.12f} vs torch {lt.item():.12f}; max |grad difference| {max(np.abs(g_ - p.grad.numpy()).max() for (_, g_), p in zip(net.params(), ps)):.1e}")
norms = []
for step in range(600):
    b = rng.choice(trn, 64, replace=False); opt.zero_grad(); loss, g = softmax_ce(net.forward(Xd[b]), yd[b]); net.backward(g)
    norms.append(opt.clip(5.0)); opt.step()
acc_np = (net.forward(Xd[tst]).argmax(1) == yd[tst]).mean()
print(f"after 600 AdamW steps: final minibatch loss {loss:.4f}, test accuracy {acc_np:.3f}, gradient norm first/last {norms[0]:.2f}/{norms[-1]:.3f}")

# C3. Symmetric initialization: identical hidden units receive identical gradients and stay identical.
for init in ("zero", "const"):
    z_net = Seq(Linear(64, 32, init), GELU(), Linear(32, 10, init)); z_opt = AdamW(z_net.params(), lr=1e-2)
    for step in range(300):
        b = rng.choice(trn, 64, replace=False); z_opt.zero_grad(); loss, g = softmax_ce(z_net.forward(Xd[b]), yd[b]); z_net.backward(g); z_opt.step()
    W1 = z_net.layers[0].W
    print(f"{init:5s} init: max |W1| {np.abs(W1).max():.2f}, max spread across the 32 hidden units' weight columns {np.abs(W1 - W1[:, :1]).max():.1e}, "
          f"test accuracy {(z_net.forward(Xd[tst]).argmax(1) == yd[tst]).mean():.3f}")
# C4. Overfit a tiny batch: a correct implementation drives the loss to ~0 on 32 examples.
t_net = make_mlp(); t_opt = AdamW(t_net.params(), lr=3e-3); xs_, ys_ = Xd[trn[:32]], rng.integers(0, 10, 32)   # random labels
for step in range(500): t_opt.zero_grad(); loss, g = softmax_ce(t_net.forward(xs_), ys_); t_net.backward(g); t_opt.step()
print(f"overfitting 32 examples with random labels: loss {loss:.2e}")
```

Every layer passed the finite-difference check with relative error below $10^{-9}$. The NumPy residual MLP (two pre-norm residual blocks of width 64 with GELU, then LayerNorm and a linear head) and a PyTorch model built from the same arrays gave the same loss to twelve digits, and their gradients agreed to $1.7\times10^{-16}$. Trained with AdamW and clipping for 600 steps of batch 64, the NumPy model reached test accuracy 0.987 on the digits. The global gradient norm was 5.50 at the first step, so the threshold of 5 was active then, and it was 0.005 at the end.

The symmetry tests show why random initialization is needed. With all weights initialized to zero, the first layer's weights stayed exactly zero and test accuracy was 0.096, the frequency of the most common class. The reason is stronger than symmetry. The hidden activations are $\mathrm{GELU}(0)=0$, so the output weights receive the gradient $h^\top G=0$, and the first-layer weights receive $X^\top(GW_2^\top\odot\phi')=0$ because $W_2=0$. Only the output bias learns. With all weights initialized to the same constant 0.05, the weights did change (largest entry 0.68), but all 32 hidden units kept identical weight columns, to the last bit, and the network behaved like a model with one hidden unit (test accuracy 0.280). Identical units receive identical gradients, and no deterministic update can separate them. Finally, the full model drove the loss on 32 examples with random labels to $1.6\times10^{-4}$, the memorization test that any correct implementation should pass.

## A Transformer block with a hand-written backward pass

**Forward pass.** A pre-norm block computes $`x\leftarrow x+\mathrm{Attn}(\mathrm{LN}_1(x))`$ and then $`x\leftarrow x+\mathrm{MLP}(\mathrm{LN}_2(x))`$ (Chapter 16). Causal multi-head attention projects $`H=\mathrm{LN}_1(x)\in\mathbb{R}^{B\times T\times D}`$ to $Q,K,V$ with one $(D,3D)$ matrix, reshapes each to $(B,h,T,d_h)$, computes scores $S=QK^\top/\sqrt{d_h}+M$ with $M_{ts}=-\infty$ for $s>t$, probabilities $P=\mathrm{softmax}(S)$ by rows, and outputs $O=PV$, which is reshaped back to $(B,T,D)$ and projected by $W_o$. Masking with $-\infty$ before the softmax makes the masked probabilities exactly zero; masking after the softmax would leave the rows unnormalized.

**Backward pass.** Given $\partial L/\partial O$ (written $dO$, per head), the product $O=PV$ gives $dV=P^\top dO$ and $dP=dO\thinspace V^\top$. For a softmax row $p=\mathrm{softmax}(s)$, the Jacobian is $\partial p_j/\partial s_i=p_j(\delta_{ij}-p_i)$, so

```math
dS_{i}=\sum_jdP_j\thinspace p_j(\delta_{ij}-p_i)=p_i\Big(dP_i-\sum_jdP_jp_j\Big),
```

that is, $dS=P\odot\big(dP-\mathrm{rowsum}(dP\odot P)\big)$, computed in $O(T^2)$ per row without forming the $T\times T$ Jacobian. Masked entries have $P=0$ and receive zero gradient. Finally $S=QK^\top/\sqrt{d_h}$ gives $dQ=dS\thinspace K/\sqrt{d_h}$ and $dK=dS^\top Q/\sqrt{d_h}$. The three gradients are reshaped to $(B,T,D)$, concatenated, and passed to the backward pass of the $QKV$ projection. FlashAttention computes the same quantities blockwise, recomputing $P$ from saved row statistics instead of storing it, and it uses the identity $\mathrm{rowsum}(dP\odot P)=\mathrm{rowsum}(dO\odot O)$, which follows from $dP=dO\thinspace V^\top$ and $O=PV$ (Chapter 39).

**KV cache.** In autoregressive decoding, the keys and values of earlier positions do not change when a new token arrives, because the mask prevents earlier positions from attending to later ones. Caching them reduces the cost of generating token $t$ from recomputing all $t$ positions to one projection and one attention row, $O(tD)$, at the price of storing $2\times\text{layers}\times h\times t\times d_h$ numbers per sequence (Chapter 44). The test is exact equality with the full causal forward pass.

```python
# D. A pre-LayerNorm causal Transformer block with a hand-written backward pass, and KV-cache decoding.
class CausalSelfAttention(Layer):
    def __init__(self, d, h, rng=rng):
        self.h, self.dh = h, d // h; self.qkv = Linear(d, 3 * d, "xavier", rng); self.o = Linear(d, d, "xavier", rng)
    def split(self, t): B, T, _ = t.shape; return t.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)   # (B, h, T, dh)
    def merge(self, t): B, h, T, dh = t.shape; return t.transpose(0, 2, 1, 3).reshape(B, T, h * dh)
    def forward(self, x):
        T = x.shape[1]; q, k, v = np.split(self.qkv.forward(x), 3, axis=-1); self.q, self.k, self.v = map(self.split, (q, k, v))
        S = self.q @ self.k.transpose(0, 1, 3, 2) / math.sqrt(self.dh) + np.triu(np.full((T, T), -np.inf), 1)
        self.P = softmax(S); return self.o.forward(self.merge(self.P @ self.v))
    def backward(self, g):
        dO = self.split(self.o.backward(g)); P = self.P
        dv = P.transpose(0, 1, 3, 2) @ dO; dP = dO @ self.v.transpose(0, 1, 3, 2)
        dS = P * (dP - (dP * P).sum(-1, keepdims=True)) / math.sqrt(self.dh)     # softmax Jacobian-vector product, row by row
        dq = dS @ self.k; dk = dS.transpose(0, 1, 3, 2) @ self.q
        return self.qkv.backward(np.concatenate([self.merge(dq), self.merge(dk), self.merge(dv)], -1))
    def params(self): return self.qkv.params() + self.o.params()
    def decode_step(self, x_t, cache):                         # one new token (B, 1, d); cache holds K, V of earlier positions
        q, k, v = map(self.split, np.split(x_t @ self.qkv.W + self.qkv.b, 3, axis=-1))
        cache["k"] = k if cache.get("k") is None else np.concatenate([cache["k"], k], 2)
        cache["v"] = v if cache.get("v") is None else np.concatenate([cache["v"], v], 2)
        P = softmax(q @ cache["k"].transpose(0, 1, 3, 2) / math.sqrt(self.dh)); return self.merge(P @ cache["v"]) @ self.o.W + self.o.b
def block(d, h, rng=rng):
    return Seq(Residual(Seq(LayerNorm(d), CausalSelfAttention(d, h, rng))), Residual(Seq(LayerNorm(d), Linear(d, 4 * d, "xavier", rng), GELU(), Linear(4 * d, d, "xavier", rng))))
d_model, n_head = 32, 4; blk = block(d_model, n_head); xt = rng.normal(size=(2, 7, d_model))
print(f"gradient check of the Transformer block: max relative error {layer_grad_check(blk, xt):.1e}")
# Oracle: the same block written with PyTorch autograd (float64), sharing the NumPy weights.
ps = [torch.tensor(w, requires_grad=True) for w, _ in blk.params()]; xt_t = torch.tensor(xt, requires_grad=True)
def torch_block(x, ps):
    g1, b1, Wqkv, bqkv, Wo, bo, g2, b2, W1, c1, W2, c2 = ps; B, T, Dm = x.shape
    q, k, v = (F.layer_norm(x, (Dm,), g1, b1, 1e-5) @ Wqkv + bqkv).split(Dm, -1)
    sp = lambda t: t.view(B, T, n_head, Dm // n_head).transpose(1, 2)
    a = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), is_causal=True).transpose(1, 2).reshape(B, T, Dm)
    x = x + a @ Wo + bo
    return x + F.gelu(F.layer_norm(x, (Dm,), g2, b2, 1e-5) @ W1 + c1, approximate="tanh") @ W2 + c2
R = rng.normal(size=xt.shape); out_t = torch_block(xt_t, ps); (out_t * torch.tensor(R)).sum().backward()
for _, gg in blk.params(): gg[...] = 0
out_np = blk.forward(xt); dx_np = blk.backward(R)
print(f"block vs PyTorch: max |output diff| {np.abs(out_np - out_t.detach().numpy()).max():.1e}, max |input-grad diff| {np.abs(dx_np - xt_t.grad.numpy()).max():.1e}, "
      f"max |param-grad diff| {max(np.abs(g_ - p.grad.numpy()).max() for (_, g_), p in zip(blk.params(), ps)):.1e}")
# Causality: changing a future token must not change earlier outputs.
x_mod = xt.copy(); x_mod[:, 5] += 10.0
print(f"causality: max change of outputs at positions 0-4 when token 5 changes {np.abs(blk.forward(x_mod)[:, :5] - blk.forward(xt)[:, :5]).max():.1e}")
# KV cache: decoding token by token with cached keys and values equals the full causal forward pass.
attn = blk.layers[0].f.layers[1]; ln1 = blk.layers[0].f.layers[0]; hseq = ln1.forward(xt); full = attn.forward(hseq); cache = {}
inc = np.concatenate([attn.decode_step(hseq[:, t:t + 1], cache) for t in range(hseq.shape[1])], 1)
print(f"KV-cache decoding vs full forward: max |diff| {np.abs(inc - full).max():.1e}; cache holds K and V of shape {cache['k'].shape}")
```

The block passed the finite-difference check with relative error $2\times10^{-9}$. Against PyTorch's `scaled_dot_product_attention` with `is_causal=True`, `layer_norm`, and tanh-GELU in float64, sharing the same weights, the outputs agreed to $9\times10^{-16}$, the input gradients to $2\times10^{-15}$, and all twelve parameter gradients to $4\times10^{-15}$. Adding 10 to every feature of token 5 left the outputs at positions 0 to 4 exactly unchanged. Decoding token by token with the cache reproduced the full forward pass to $7\times10^{-16}$, with a cache of shape $(B,h,T,d_h)=(2,4,7,8)$ for keys and for values.

## Convolution, pooling, and recurrence

**im2col and its adjoint.** A convolution with $C_{\mathrm{in}}$ input channels, kernel size $k$, stride $s$, and padding $p$ is a matrix product once the input patches are unrolled. The function `im2col` copies each $C_{\mathrm{in}}\times k\times k$ patch into a column, giving a matrix of shape $(C_{\mathrm{in}}k^2,H_oW_o)$ per image, with $H_o=\lfloor(H+2p-k)/s\rfloor+1$, and the convolution is $Y=W\cdot\mathrm{cols}+b$ with $W\in\mathbb{R}^{C_{\mathrm{out}}\times C_{\mathrm{in}}k^2}$ (Chapter 14). By the Linear rule, $dW=dY\cdot\mathrm{cols}^\top$ and $d\thinspace \mathrm{cols}=W^\top dY$. The input gradient is then obtained by `col2im`, which adds every column entry back to the pixel it was copied from. Because `im2col` is a linear map $x\mapsto\mathcal{C}x$ that copies entries, its adjoint $\mathcal{C}^\top$ sums copies, which is exactly `col2im`, and the chain rule requires $dx=\mathcal{C}^\top d\thinspace \mathrm{cols}$. Overlapping patches (stride smaller than the kernel) make the summation essential: a pixel used by several patches receives the sum of their gradients. This is the matrix form of the statement that the input gradient of a convolution is a transposed convolution.

**Max pooling and ties.** The output of a pooling window is its maximum, so the gradient flows only to the input that attained it; the derivative with respect to the others is zero. When several inputs tie, the function is not differentiable there, and implementations choose a subgradient by routing the whole gradient to one of them. NumPy's `argmax` and PyTorch's CPU kernel both choose the first maximum in scan order, and the test checks that this convention is reproduced and that the total gradient mass is conserved.

**LSTM backpropagation through time.** With gates $i,f,o=\sigma(\cdot)$ and candidate $g=\tanh(\cdot)$ computed from $a_t=x_tW_x+h_{t-1}W_h+b$, the cell is $c_t=f_t\odot c_{t-1}+i_t\odot g_t$ and the output is $h_t=o_t\odot\tanh(c_t)$ (Chapter 15). Going backward, the gradient reaching $h_t$ is the external one plus $dh^{\mathrm{next}}$ from step $t+1$. Then

```math
dc_t=dc^{\mathrm{next}}+dh_t\odot o_t\odot(1-\tanh^2c_t),\qquad dc^{\mathrm{next}}\leftarrow dc_t\odot f_t,
```

and the gate pre-activation gradients are $dc_t\odot g_t\odot i_t(1-i_t)$ for $i$, $dc_t\odot c_{t-1}\odot f_t(1-f_t)$ for $f$, $dc_t\odot i_t\odot(1-g_t^2)$ for $g$, and $dh_t\odot\tanh c_t\odot o_t(1-o_t)$ for $o$. These give $dW_x\mathrel{+}=x_t^\top da_t$, $dW_h\mathrel{+}=h_{t-1}^\top da_t$, $dx_t=da_tW_x^\top$, and $dh^{\mathrm{next}}=da_tW_h^\top$. The cell path multiplies the gradient only by $f_t$ per step, with no squashing derivative, which is why the LSTM preserves gradients over long spans when the forget gate is near 1. PyTorch stores the gate weights in the order $i,f,g,o$ and keeps two bias vectors whose sum enters the pre-activation, and both details must be reproduced to compare against it.

```python
# E. Convolution by im2col with a col2im backward pass, and max pooling with ties.
def im2col(x, k, s, p):                                      # x: (B, C, H, W) -> columns (B, C*k*k, Ho*Wo)
    B, C, H, W = x.shape; xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))); Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    cols = np.empty((B, C, k, k, Ho, Wo))
    for i in range(k):
        for j in range(k): cols[:, :, i, j] = xp[:, :, i:i + s * Ho:s, j:j + s * Wo:s]
    return cols.reshape(B, C * k * k, Ho * Wo), (Ho, Wo)
def col2im(cols, shape, k, s, p):                            # adjoint of im2col: scatter-add every column entry back to its pixel
    B, C, H, W = shape; Ho, Wo = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
    cols = cols.reshape(B, C, k, k, Ho, Wo); xp = np.zeros((B, C, H + 2 * p, W + 2 * p))
    for i in range(k):
        for j in range(k): xp[:, :, i:i + s * Ho:s, j:j + s * Wo:s] += cols[:, :, i, j]
    return xp[:, :, p:p + H, p:p + W]
class Conv2d(Layer):
    def __init__(self, c_in, c_out, k, s=1, p=0, rng=rng):
        self.k, self.s, self.p = k, s, p; self.W = rng.normal(0, math.sqrt(2 / (c_in * k * k)), (c_out, c_in * k * k)); self.b = np.zeros(c_out)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)
    def forward(self, x):
        self.shape = x.shape; self.cols, (Ho, Wo) = im2col(x, self.k, self.s, self.p)
        return (np.einsum("ok,bkl->bol", self.W, self.cols) + self.b[:, None]).reshape(x.shape[0], -1, Ho, Wo)
    def backward(self, g):
        g = g.reshape(g.shape[0], g.shape[1], -1); self.dW += np.einsum("bol,bkl->ok", g, self.cols); self.db += g.sum((0, 2))
        return col2im(np.einsum("ok,bol->bkl", self.W, g), self.shape, self.k, self.s, self.p)
    def params(self): return [(self.W, self.dW), (self.b, self.db)]
class MaxPool2d(Layer):                                      # k x k, stride k; the gradient goes to the first maximum in each window
    def __init__(self, k): self.k = k
    def forward(self, x):
        B, C, H, W = x.shape; k = self.k; win = x.reshape(B, C, H // k, k, W // k, k).transpose(0, 1, 2, 4, 3, 5).reshape(B, C, H // k, W // k, k * k)
        self.arg, self.shape = win.argmax(-1), x.shape; return win.max(-1)
    def backward(self, g):
        B, C, H, W = self.shape; k = self.k; out = np.zeros((B, C, H // k, W // k, k * k))
        np.put_along_axis(out, self.arg[..., None], g[..., None], -1)
        return out.reshape(B, C, H // k, W // k, k, k).transpose(0, 1, 2, 4, 3, 5).reshape(self.shape)
conv = Conv2d(3, 5, 3, s=2, p=1); xc = rng.normal(size=(2, 3, 9, 9))
print(f"gradient check Conv2d (stride 2, padding 1): max relative error {layer_grad_check(conv, xc):.1e}")
Wt = torch.tensor(conv.W.reshape(5, 3, 3, 3), requires_grad=True); xct = torch.tensor(xc, requires_grad=True)
yt = F.conv2d(xct, Wt, torch.tensor(conv.b), stride=2, padding=1); Rc = rng.normal(size=yt.shape); (yt * torch.tensor(Rc)).sum().backward()
conv.dW[...] = 0; yn = conv.forward(xc); dxn = conv.backward(Rc)
print(f"Conv2d vs F.conv2d: output {np.abs(yn - yt.detach().numpy()).max():.1e}, input grad {np.abs(dxn - xct.grad.numpy()).max():.1e}, weight grad {np.abs(conv.dW - Wt.grad.numpy().reshape(5, -1)).max():.1e}")
xq = rng.integers(0, 3, size=(2, 2, 6, 6)).astype(float); pool = MaxPool2d(2)   # small integers: many ties
xqt = torch.tensor(xq, requires_grad=True); Rp = rng.normal(size=(2, 2, 3, 3)); (F.max_pool2d(xqt, 2) * torch.tensor(Rp)).sum().backward()
pool.forward(xq); dpn = pool.backward(Rp)
win_ties = (xq.reshape(2, 2, 3, 2, 3, 2).transpose(0, 1, 2, 4, 3, 5).reshape(2, 2, 3, 3, 4) == xq.reshape(2, 2, 3, 2, 3, 2).max((3, 5))[..., None]).sum(-1) > 1
print(f"MaxPool with ties ({win_ties.mean():.0%} of windows tied): max |grad diff| vs PyTorch {np.abs(dpn - xqt.grad.numpy()).max():.1e}; gradient mass conserved {np.isclose(dpn.sum(), Rp.sum())}")

# F. LSTM forward and backpropagation through time, checked against torch.nn.LSTM.
def lstm_forward(x, h0, c0, Wx, Wh, b):                      # gates in PyTorch order i, f, g, o; x: (T, B, d)
    T, H = x.shape[0], h0.shape[1]; hs, cs, cache = [h0], [c0], []
    for t in range(T):
        a = x[t] @ Wx + hs[-1] @ Wh + b; i, f, g, o = (1 / (1 + np.exp(-a[:, :H])), 1 / (1 + np.exp(-a[:, H:2 * H])), np.tanh(a[:, 2 * H:3 * H]), 1 / (1 + np.exp(-a[:, 3 * H:])))
        c = f * cs[-1] + i * g; h = o * np.tanh(c); cache.append((i, f, g, o, c)); hs.append(h); cs.append(c)
    return np.stack(hs[1:]), hs, cs, cache
def lstm_backward(dhs, x, hs, cs, cache, Wx, Wh):            # dhs: gradient of the loss w.r.t. every output h_t
    T, H = x.shape[0], Wh.shape[0]; dWx, dWh, db = np.zeros_like(Wx), np.zeros_like(Wh), np.zeros(4 * H); dx = np.zeros_like(x)
    dh_next, dc_next = np.zeros_like(hs[0]), np.zeros_like(cs[0])
    for t in reversed(range(T)):
        i, f, g, o, c = cache[t]; dh = dhs[t] + dh_next; tc = np.tanh(c)
        dc = dc_next + dh * o * (1 - tc ** 2)                    # the cell path: the only route that is not squashed at every step
        da = np.concatenate([dc * g * i * (1 - i), dc * cs[t] * f * (1 - f), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], 1)
        dWx += x[t].T @ da; dWh += hs[t].T @ da; db += da.sum(0); dx[t] = da @ Wx.T; dh_next = da @ Wh.T; dc_next = dc * f
    return dx, dWx, dWh, db, dh_next, dc_next
Tq, Bq, dq_, Hq = 12, 3, 5, 6; lstm = nn.LSTM(dq_, Hq).double(); xs = rng.normal(size=(Tq, Bq, dq_))
Wx, Wh = lstm.weight_ih_l0.detach().numpy().T.copy(), lstm.weight_hh_l0.detach().numpy().T.copy(); bb = (lstm.bias_ih_l0 + lstm.bias_hh_l0).detach().numpy()
h0, c0 = np.zeros((Bq, Hq)), np.zeros((Bq, Hq)); out, hs, cs, cache = lstm_forward(xs, h0, c0, Wx, Wh, bb)
xs_t = torch.tensor(xs, requires_grad=True); out_t, _ = lstm(xs_t); Rl = rng.normal(size=out.shape); (out_t * torch.tensor(Rl)).sum().backward()
dx, dWx, dWh, db_, _, _ = lstm_backward(Rl, xs, hs, cs, cache, Wx, Wh)
print(f"LSTM vs torch.nn.LSTM: output {np.abs(out - out_t.detach().numpy()).max():.1e}, input grad {np.abs(dx - xs_t.grad.numpy()).max():.1e}, "
      f"W_ih grad {np.abs(dWx.T - lstm.weight_ih_l0.grad.numpy()).max():.1e}, W_hh grad {np.abs(dWh.T - lstm.weight_hh_l0.grad.numpy()).max():.1e}, bias grad {np.abs(db_ - lstm.bias_ih_l0.grad.numpy()).max():.1e}")
```

The NumPy convolution with stride 2 and padding 1 passed the finite-difference check (relative error $5\times10^{-10}$) and matched `F.conv2d` in output ($9\times10^{-16}$), input gradient ($4\times10^{-16}$), and weight gradient ($4\times10^{-15}$). Max pooling on small-integer inputs, where half of the $2\times2$ windows had tied maxima, gave exactly PyTorch's gradient, and the total gradient equalled the total upstream gradient. The LSTM matched `torch.nn.LSTM` over 12 steps in output and in all gradients to below $10^{-15}$. The last digits of these tiny differences vary between runs, because multithreaded BLAS sums in a nondeterministic order.

## Classical algorithms

**Decision trees.** A CART classifier chooses, at each node, the feature $j$ and threshold that most reduce the weighted Gini impurity $G=1-\sum_kp_k^2$ (Chapter 9). Testing every threshold by recounting the classes on each side costs $O(n^2)$ per feature. Sorting each feature once and sweeping the sorted order while updating prefix class counts costs $O(n\log n)$ for the sort plus $O(nK)$ for the sweep with $K$ classes. Thresholds are placed midway between consecutive distinct values only, since a split between equal values is not realizable.

**k-means++.** Lloyd's algorithm alternates assignment to the nearest centre and recomputation of centres as means (Chapter 10). The k-means++ initialization picks each new centre with probability proportional to the squared distance from the nearest existing centre, which gives an expected cost within $O(\log k)$ of the optimum before any Lloyd iterations (Arthur and Vassilvitskii, 2007). A cluster can become empty; the implementation must handle it, here by moving its centre to the point farthest from its current centre.

**Gaussian naive Bayes.** The class-conditional density is a product of univariate Gaussians, and the posterior is computed in log space, $`\log p(c\mid x)=\log\pi_c+\sum_j\log\mathcal{N}(x_j;\mu_{cj},\sigma^2_{cj})-\mathrm{LSE}_c(\cdot)`$, because a product of 64 densities underflows. A small variance floor (scikit-learn adds $10^{-9}$ times the largest feature variance) prevents division by zero for constant pixels.

**k-nearest neighbours.** Pairwise squared distances are computed with the expansion $\Vert a-b\Vert^2=\Vert a\Vert^2-2a^\top b+\Vert b\Vert^2$, which turns the computation into one matrix product. The expansion subtracts large, nearly equal numbers, so rounding can produce small negative values, and the square root of a negative number is `nan`. Clamping at zero before taking a square root prevents spurious negative distances. It cannot restore information already lost to rounding. When nearby points must be distinguished, use the direct difference or verify a centered or higher-precision calculation.

```python
# G. Classical algorithms from scratch, checked against scikit-learn.
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
def best_split(X, y, n_cls):                                  # O(d n log n): sort each feature once, scan prefix class counts
    n, best = len(y), (0.0, None, None)
    tot = np.bincount(y, minlength=n_cls); gini_parent = 1 - ((tot / n) ** 2).sum()
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j], kind="stable"); xs, ys = X[o, j], y[o]
        left = np.cumsum(np.eye(n_cls)[ys], 0)[:-1]; nl = np.arange(1, n)[:, None]; right = tot - left
        g = (nl[:, 0] * (1 - ((left / nl) ** 2).sum(1)) + (n - nl[:, 0]) * (1 - ((right / (n - nl)) ** 2).sum(1))) / n
        valid = xs[1:] > xs[:-1]                              # only split between distinct values
        if valid.any():
            k = np.where(valid, gini_parent - g, -np.inf).argmax()
            if gini_parent - g[k] > best[0] + 1e-12: best = (gini_parent - g[k], j, (xs[k] + xs[k + 1]) / 2)
    return best
def grow(X, y, n_cls, depth):
    counts = np.bincount(y, minlength=n_cls)
    if depth == 0 or counts.max() == len(y): return ("leaf", counts.argmax())
    gain, j, thr = best_split(X, y, n_cls)
    if j is None: return ("leaf", counts.argmax())
    m = X[:, j] <= thr; return ("node", j, thr, grow(X[m], y[m], n_cls, depth - 1), grow(X[~m], y[~m], n_cls, depth - 1))
def predict_tree(node, x):
    while node[0] == "node": node = node[3] if x[node[1]] <= node[2] else node[4]
    return node[1]
t0 = time.perf_counter(); tree = grow(Xd[trn], yd[trn], 10, 6); t_ours = time.perf_counter() - t0
ours = np.array([predict_tree(tree, x) for x in Xd[tst]])
sk = DecisionTreeClassifier(max_depth=6, random_state=0).fit(Xd[trn], yd[trn]).predict(Xd[tst])
print(f"CART depth 6: our test accuracy {(ours == yd[tst]).mean():.3f}, scikit-learn {(sk == yd[tst]).mean():.3f}, agreement {(ours == sk).mean():.3f}, our fit time {t_ours:.2f} s")
def kmeans_pp(X, k, iters=100, rng=rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):                                    # k-means++: sample proportional to squared distance to the nearest centre
        d2 = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1); C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C)
    for _ in range(iters):
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None]; a = d2.argmin(1); newC = C.copy()
        for c in range(k):
            if (a == c).any(): newC[c] = X[a == c].mean(0)
            else: newC[c] = X[d2.min(1).argmax()]                # empty cluster: reseed at the worst-served point
        if np.allclose(newC, C): break
        C = newC
    return C, ((X - C[a]) ** 2).sum()
inert = [kmeans_pp(Xd, 10, rng=np.random.default_rng(s))[1] for s in range(5)]
print(f"k-means++ inertia (best of 5 seeds) {min(inert):.1f}, scikit-learn (n_init=5) {KMeans(10, n_init=5, random_state=0).fit(Xd).inertia_:.1f}")
def gnb_fit(X, y, var_smoothing=1e-9):
    cls = np.unique(y); eps = var_smoothing * X.var(0).max()
    return cls, np.array([X[y == c].mean(0) for c in cls]), np.array([X[y == c].var(0) + eps for c in cls]), np.log(np.array([(y == c).mean() for c in cls]))
def gnb_log_proba(model, X):
    cls, mu, var, lp = model
    jl = lp - 0.5 * np.log(2 * np.pi * var).sum(1) - 0.5 * (((X[:, None] - mu[None]) ** 2) / var[None]).sum(-1)   # joint log-likelihood
    return jl - logsumexp(jl)[:, None]
gm = gnb_fit(Xd[trn], yd[trn]); skg = GaussianNB().fit(Xd[trn], yd[trn])
print(f"Gaussian naive Bayes: max |log-proba diff| vs scikit-learn {np.abs(gnb_log_proba(gm, Xd[tst]) - skg.predict_log_proba(Xd[tst])).max():.1e}, accuracy {(gnb_log_proba(gm, Xd[tst]).argmax(1) == yd[tst]).mean():.3f}")
def knn_predict(Xtr, ytr, Xq, k):
    d2 = np.maximum((Xq ** 2).sum(1)[:, None] - 2 * Xq @ Xtr.T + (Xtr ** 2).sum(1)[None], 0)   # clamp: rounding can make it negative
    if not 1 <= k <= len(Xtr):
        raise ValueError("k must be between 1 and the number of training rows")
    neighbors = np.argpartition(d2, k - 1, axis=1)[:, :k]
    return np.array([np.bincount(ytr[row], minlength=10).argmax() for row in neighbors])
Xf32 = (Xd[trn] + rng.normal(0, 0.1, Xd[trn].shape) + 3.0).astype(np.float32); sq = (Xf32 ** 2).sum(1)   # shifted, noisy copy in float32
self_d2 = np.diag(sq[:, None] - 2 * Xf32 @ Xf32.T + sq[None])   # each point's squared distance to itself by the expansion; exact value 0
print(f"k-NN (k=5): accuracy {(knn_predict(Xd[trn], yd[trn], Xd[tst], 5) == yd[tst]).mean():.3f}, scikit-learn {KNeighborsClassifier(5).fit(Xd[trn], yd[trn]).score(Xd[tst], yd[tst]):.3f}; "
      f"float32 self-distances by expansion: {np.mean(self_d2 < 0):.0%} negative, range [{self_d2.min():.1e}, {self_d2.max():.1e}]")
```

The from-scratch CART tree of depth 6 reached test accuracy 0.715, against 0.713 for scikit-learn's tree of the same depth, with 98.5% of test predictions identical. The remaining differences come from ties between equally good splits, which scikit-learn breaks by a random feature order. The tree was fitted in about 0.1 s. The best k-means++ run over five seeds reached inertia 4552.7, against 4551.5 for scikit-learn with five initializations. Gaussian naive Bayes matched scikit-learn's log-probabilities to $5\times10^{-7}$, with accuracy 0.814. k-NN with $k=5$ matched scikit-learn's accuracy of 0.977. On a shifted, noisy float32 copy of the training data, the expansion gave squared distances of points to themselves, which are exactly zero, between $-7.3\times10^{-4}$ and $6.1\times10^{-4}$, with 34% of them negative, so an unclamped square root would have returned `nan` for a third of the points.

### Recover a short distance between large coordinates

Take one-dimensional points 4096 and 4097. Their squared distance is $(4097-4096)^2=1$. The expanded formula subtracts terms of order $10^7$. In float32, $4097^2=16{,}785{,}409$ rounds to $16{,}785{,}408$. The other two terms then cancel the rounded value exactly and the expanded result is zero. Clamping at zero leaves it zero, so a nearest-neighbor search could mistake these points for duplicates.

For a block of rows $A$ and $B$, the expansion needs no array indexed by $(\text{row of A},\text{row of B},\text{coordinate})$. To retain that property, you can subtract a common origin from both sets of rows before the matrix multiply. Point differences are preserved in exact arithmetic. Choose an origin near these rows and check a reference using direct differences. Centering cannot recover coordinates that were rounded to the same stored number before the calculation.

```python
import numpy as np

a = np.array([4096, 4096], dtype=np.float32)
b = np.array([4096, 4097], dtype=np.float32)
direct = (a[:, None] - b[None, :]) ** 2
expanded = a[:, None] ** 2 - 2 * a[:, None] * b[None, :] + b[None, :] ** 2
assert np.array_equal(direct, [[0, 1], [0, 1]])
assert np.array_equal(expanded, [[0, 0], [0, 0]])

origin = np.float32(4096)
ac, bc = (a - origin)[:, None], (b - origin)[None, :]
assert np.array_equal(ac ** 2 - 2 * ac * bc + bc ** 2, direct)
a64, b64 = a[:, None].astype(np.float64), b[None, :].astype(np.float64)
assert np.array_equal(a64 ** 2 - 2 * a64 * b64 + b64 ** 2, direct)
```

## The loss toolkit of RL fine-tuning

**Token log-probabilities and masks.** A policy's log-probability of a generated sequence is the sum, over response tokens, of the log-softmax at each position gathered at the token that was generated. The logits at position $t$ predict token $t+1$, so the logits and the tokens must be shifted by one before gathering, a common off-by-one bug. Prompt tokens and padding are excluded with a mask, and every mean must be a masked mean. Whether the mean is taken over all tokens of the batch (token-level) or first within each sequence and then over sequences (sequence-level) changes the weighting: token-level means give a long response more total weight, sequence-level means give each response equal weight, so its tokens get less weight each (Chapter 36). For a sequence-level average, leave out any response with zero valid tokens. The helper below returns zero for that row so it can also be used in a batch reduction, but it does not count the row as an observation. If a global batch is entirely empty, skip the optimizer update, including any momentum or weight-decay update. In distributed training, sum the numerator and valid count across devices before dividing, and have all ranks take the same action on an empty global batch.

**Generalized advantage estimation.** With TD residuals $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$, the GAE advantage is $\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}$, computed backward by $\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}$ (Chapter 29). Two limits give tests. At $\lambda=0$, $\hat A_t=\delta_t$. At $\lambda=1$ the sum telescopes, $\sum_l\gamma^l(r_{t+l}+\gamma V_{t+l+1}-V_{t+l})=\sum_l\gamma^lr_{t+l}-V_t$ (when the final bootstrap value is zero), the Monte Carlo return minus the baseline.

**PPO loss and diagnostics.** With ratio $\rho_t=\exp(\log\pi_\theta-\log\pi_{\mathrm{old}})$, the clipped surrogate is $-\mathbb{E}[\min(\rho_tA_t,\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)]$. At $\rho=1$ (the first minibatch after a rollout) the loss equals minus the mean advantage, a test. The gradient is exactly zero for tokens where the clipped term is the minimum and is constant, that is, where $\rho>1+\epsilon$ with $A>0$ or $\rho<1-\epsilon$ with $A<0$. The *clip fraction* (the share of tokens with $\vert\rho-1\vert>\epsilon$) and an approximate KL between the new and old policies are the standard health metrics; a clip fraction that stays high means the learning rate or the number of epochs per rollout is too large.

Clipping does not bound the loss in every direction. For a negative advantage, an arbitrarily large positive log-ratio is still active and can overflow. It is legitimate to reject that update as numerically invalid. Clamping that ratio to a convenient finite number silently changes the objective. For a positive advantage on the same token, choose the upper clipped branch before calling the exponential. The laboratory uses that ordering, ignores masked entries before numerical operations, and checks extreme ratios in both NumPy and autograd.

**KL estimators.** Let $q$ denote the distribution used to sample a token $x$, let $p$ be the comparison distribution, and assume both are positive on the same tokens. Set $d=\log p(x)-\log q(x)$ and $r=e^d=p(x)/q(x)$. The mean of $k_1=-d$ under $q$ is $\mathrm{KL}(q\Vert p)$ by definition. Individual values of $k_1$ can be negative even though the expectation is nonnegative.

The estimator $k_3=e^d-1-d$ adds $r-1$ to $k_1$. The added term has mean zero because $\mathbb E_q[r]=\sum_xp(x)=1$, so $k_3$ estimates the same KL with no bias. It is nonnegative on each draw because $e^d\ge 1+d$. When $d$ is close to zero, expanding $e^d$ gives $k_3=d^2/2+O(d^3)$. This explains the second-order estimator $k_2=d^2/2$ and the small variance often seen with $k_3$ when the policies are close. For very different distributions, a rare large ratio can make the variance of $k_3$ larger than that of $k_1$. When sampling old-policy tokens for a PPO update, use $q=\pi_{\rm old}$ and $p=\pi_\theta$ for a diagnostic of $\mathrm{KL}(\pi_{\rm old}\Vert\pi_\theta)$. [Schulman, Approximating KL Divergence](https://joschu.net/blog/kl-approx.html).

**Adaptive KL coefficient.** Ziegler et al. (2019) adjust the KL coefficient with a proportional controller, $\beta\leftarrow\beta(1+K\thinspace e)$, where $`e=\mathrm{clip}(\mathrm{KL}/\mathrm{KL}_{\mathrm{target}}-1,-0.2,0.2)`$ and $K$ is the number of samples in the update divided by a horizon. The clipping bounds how fast $\beta$ can move.

```python
# H. Losses and estimators of RL fine-tuning, with the tests that pin them down.
def token_logprobs(logits, tokens):                          # logits (B, T, V) predicting tokens (B, T): gather the chosen entries
    return np.take_along_axis(log_softmax(logits), tokens[..., None], -1)[..., 0]
def masked_mean(x, mask, axis=None):
    valid = np.broadcast_to(np.asarray(mask, dtype=bool), np.shape(x))
    total = np.where(valid, x, 0).sum(axis)
    count = valid.sum(axis)
    return total / np.maximum(count, 1)

assert np.array_equal(
    masked_mean(np.array([[np.nan, 2.0], [np.inf, np.nan]]), [[0, 1], [0, 0]], axis=1),
    [2.0, 0.0],
)
def gae(rewards, values, gamma, lam):                       # values has one more entry (bootstrap); returns advantages
    T = len(rewards); adv = np.zeros(T); last = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]; last = delta + gamma * lam * last; adv[t] = last
    return adv
r_ = rng.normal(size=8); V_ = rng.normal(size=9); V_[-1] = 0.0; gm_ = 0.97
mc = np.array([sum(gm_ ** (k - t) * r_[k] for k in range(t, 8)) for t in range(8)])
print(f"GAE lambda=1 equals Monte Carlo return minus V: {np.abs(gae(r_, V_, gm_, 1.0) - (mc - V_[:8])).max():.1e}; "
      f"lambda=0 equals the TD residual: {np.abs(gae(r_, V_, gm_, 0.0) - (r_ + gm_ * V_[1:] - V_[:-1])).max():.1e}")
def ppo_loss(logp_new, logp_old, adv, mask, clip=0.2):
    if not 0 < clip < 1:
        raise ValueError("clip must be between zero and one")
    valid = np.asarray(mask, dtype=bool)
    # Index first so a masked NaN cannot contaminate the subtraction.
    log_ratio = logp_new[valid] - logp_old[valid]
    advantage = adv[valid]
    if log_ratio.size == 0:
        return 0.0, dict(clip_frac=0.0, approx_kl=0.0)
    if not np.all(np.isfinite(log_ratio)) or not np.all(np.isfinite(advantage)):
        raise ValueError("valid tokens require finite log-ratios and advantages")

    low = np.log1p(-clip)
    high = np.log1p(clip)
    positive = advantage > 0
    negative = advantage < 0
    objective = np.zeros_like(advantage, dtype=float)
    # Select the active branch in log space before exponentiating.
    objective[positive] = np.exp(np.minimum(log_ratio[positive], high)) * advantage[positive]
    with np.errstate(over="raise"):
        objective[negative] = np.exp(np.maximum(log_ratio[negative], low)) * advantage[negative]
        loss = -objective.mean()
    # Very large positive ratios can make the KL diagnostic +inf.
    with np.errstate(over="ignore"):
        approx_kl = np.mean(np.expm1(log_ratio) - log_ratio)
    clip_frac = np.mean((log_ratio < low) | (log_ratio > high))
    return loss, dict(clip_frac=clip_frac, approx_kl=approx_kl)

extreme_loss, extreme_stats = ppo_loss(
    np.array([1000.0, -1000.0, np.nan]), np.zeros(3),
    np.array([1.0, -1.0, np.nan]), np.array([1, 1, 0]),
)
assert np.isclose(extreme_loss, -0.2)
assert np.isposinf(extreme_stats["approx_kl"])
assert ppo_loss(np.array([np.nan]), np.array([np.nan]), np.array([np.nan]), [0])[0] == 0.0

# Check the stable clipped branches using autograd as well.
extreme_log_ratio = torch.tensor([1000.0, -1000.0], requires_grad=True)
upper = extreme_log_ratio.new_tensor(np.log1p(0.2))
lower = extreme_log_ratio.new_tensor(np.log1p(-0.2))
extreme_objective = (
    torch.exp(torch.minimum(extreme_log_ratio[0], upper))
    - torch.exp(torch.maximum(extreme_log_ratio[1], lower))
)
(-extreme_objective / 2).backward()
assert torch.equal(extreme_log_ratio.grad, torch.zeros_like(extreme_log_ratio))
B_, T_, V__ = 4, 6, 11; logits_old = rng.normal(size=(B_, T_, V__)); toks = rng.integers(0, V__, (B_, T_))
mask = (np.arange(T_)[None] < np.array([6, 4, 5, 2])[:, None]).astype(float)       # response lengths 6, 4, 5, 2
lp_old = token_logprobs(logits_old, toks); adv_ = rng.normal(size=(B_, T_))
l0, s0 = ppo_loss(lp_old, lp_old, adv_, mask)
print(f"PPO at ratio 1: loss {l0:.6f} = -mean advantage {-masked_mean(adv_, mask):.6f}; clip fraction {s0['clip_frac']:.2f}")
lt_ = torch.tensor(logits_old + 0.5 * rng.normal(size=logits_old.shape), requires_grad=True)
lp_new_t = torch.gather(torch.log_softmax(lt_, -1), -1, torch.tensor(toks)[..., None])[..., 0]
ratio_t = torch.exp(lp_new_t - torch.tensor(lp_old)); A_t = torch.tensor(adv_); M_t = torch.tensor(mask)
loss_t = -(torch.minimum(ratio_t * A_t, ratio_t.clamp(0.8, 1.2) * A_t) * M_t).sum() / M_t.sum(); loss_t.backward()
l1, s1 = ppo_loss(lp_new_t.detach().numpy(), lp_old, adv_, mask)
clipped_out = ((((ratio_t > 1.2) & (A_t > 0)) | ((ratio_t < 0.8) & (A_t < 0))) & (M_t > 0)).detach().numpy()
gtok = lt_.grad.abs().sum(-1).numpy()
print(f"PPO after a perturbation: loss NumPy {l1:.6f} vs torch {loss_t.item():.6f}; clip fraction {s1['clip_frac']:.2f}, approx KL {s1['approx_kl']:.3f}; "
      f"gradient on clipped-and-inactive tokens {gtok[clipped_out].max() if clipped_out.any() else 0:.1e}, on padding {gtok[mask == 0].max():.1e}")
seq_mean = masked_mean(masked_mean(adv_, mask, 1), mask.any(axis=1)); tok_mean = masked_mean(adv_, mask)
print(f"sequence-mean vs token-mean of the same per-token values: {seq_mean:.4f} vs {tok_mean:.4f} (they weight long responses differently)")
# KL estimators for KL(q || p) from samples x ~ q, with r = p(x) / q(x): k1 = -log r, k2 = (log r)^2 / 2, k3 = (r - 1) - log r.
for mu_p in (0.1, 0.5, 1.0):
    xq_ = rng.normal(0, 1, 200000); logr = -0.5 * (xq_ - mu_p) ** 2 + 0.5 * xq_ ** 2; r = np.exp(logr); true = mu_p ** 2 / 2
    ks = {"k1": -logr, "k2": logr ** 2 / 2, "k3": (r - 1) - logr}
    print(f"KL(N(0,1) || N({mu_p},1)) = {true:.4f}: " + ", ".join(f"{k} mean {v.mean():.4f} sd {v.std():.3f}" for k, v in ks.items()))
class AdaptiveKL:                                            # proportional controller for the KL coefficient (Ziegler et al., 2019)
    def __init__(self, beta, target, horizon): self.beta, self.target, self.horizon = beta, target, horizon
    def update(self, kl, n_steps):
        err = np.clip(kl / self.target - 1, -0.2, 0.2); self.beta *= 1 + err * n_steps / self.horizon; return self.beta
ctl = AdaptiveKL(0.1, 6.0, 10000); betas = [ctl.update(12.0, 256) for _ in range(50)]
print(f"adaptive KL: observed KL twice the target for 50 updates raises beta from 0.1 to {betas[-1]:.3f}")
```

GAE with $\lambda=1$ reproduced the Monte Carlo return minus the value baseline to $8\times10^{-16}$, and with $\lambda=0$ it reproduced the TD residuals exactly. At ratio 1, the PPO loss equalled minus the masked mean advantage (0.204411), with clip fraction 0. After perturbing the logits, the NumPy and PyTorch losses agreed (0.279890), the clip fraction was 0.65 and the approximate KL 0.145, and the PyTorch gradient was exactly zero on padding tokens and on every token whose clipped term was active. The same per-token values averaged to 0.0041 per sequence and to $-0.2044$ per token, which shows how much the choice of mean can change a loss with responses of lengths 6, 4, 5, and 2. For $\mathrm{KL}(\mathcal{N}(0,1)\Vert\mathcal{N}(\mu,1))=\mu^2/2$ with 200,000 samples, $k_1$ and $k_3$ have the expectation derived above, and their sample means were close to the exact values, while $k_2$ overestimated the KL by 6% at $\mu=0.5$ (0.1325 against 0.125) and by 25% at $\mu=1$ (0.626 against 0.5). The standard deviation of $k_3$ was 0.007, 0.185, and 0.832, against 0.100, 0.500, and 1.000 for $k_1$, a reduction by a factor of 14 when the distributions are close. The KL controller, facing a KL twice its target for 50 updates of 256 samples with horizon 10,000, raised $\beta$ from 0.1 to 0.129, about 0.5% per update, which shows how slowly it reacts by design.

## Interview questions with model answers

**"Implement softmax cross-entropy. What can go wrong?"** Compute the log-sum-exp with the maximum subtracted and the loss as $\mathrm{LSE}(z)-z_y$; never take the log of a softmax. The gradient is $p-\mathrm{onehot}(y)$, divided by the batch size for a mean. Test with extreme logits, with the shift invariance, and with a finite-difference check in float64.

**"Derive the LayerNorm backward pass."** With $u=\gamma\odot g$, $dx=r(u-\bar u-\hat x\thinspace \overline{u\odot\hat x})$, where bars are means over the normalized dimension. The two corrections remove the components of $u$ along the directions in which $\hat x$ is invariant: a common shift and a rescaling of the centred input.

**"Write the backward pass of attention."** $dV=P^\top dO$, $dP=dO\thinspace V^\top$, $dS=P\odot(dP-\mathrm{rowsum}(dP\odot P))$, $dQ=dS\thinspace K/\sqrt{d_h}$, $dK=dS^\top Q/\sqrt{d_h}$. Masked positions have $P=0$ and get no gradient.

**"Your gradient check fails with relative error $10^{-4}$. Is there a bug?"** Check the precision and step size first: in float32 a correct gradient cannot be verified beyond about $10^{-4}$ to $10^{-5}$. Repeat in float64 with $h\approx10^{-5}$. Then check for kinks (ReLU, max) near the inputs, for randomness (dropout masks must be fixed between the two evaluations), and for batch-dependent layers (BatchNorm in training mode couples examples). If the error persists, check layers one at a time.

**"Why does a model with all-zero weights not learn?"** Identical units receive identical gradients and remain identical, so the network has the capacity of a single unit. With activations that vanish at zero, such as ReLU, tanh, or GELU, even that unit receives no gradient, since the output layer's gradient is proportional to zero hidden activations. Biases can be initialized to zero; weights must be random.

**"Why does Adam need bias correction?"** The moment estimates start at zero, so after $t$ steps their expectation is $(1-\beta^t)$ times the true moment. Dividing by $1-\beta^t$ removes the bias. Without it, the second moment is underestimated more than the first early on, since $\beta_2$ is closer to 1, and the first updates are too large.

**"How do you get the input gradient of a convolution?"** Apply the transposed weight matrix to the output gradient in column form and scatter-add the columns back to pixels with col2im, the adjoint of im2col. Equivalently, it is a transposed convolution with the same kernel.

**"Which KL estimator would you use in RLHF, and why?"** $k_3=(r-1)-\log r$: it is unbiased, nonnegative for every sample, and often has lower variance than $-\log r$ for nearby policies. If rarely sampled tokens carry very large ratios, its variance can be higher. $k_2$ is a local approximation whose expectation need not equal the KL divergence.

**"How would you test a GAE implementation?"** At $\lambda=0$ it must equal the TD residuals; at $\lambda=1$, with a zero terminal value, it must equal discounted returns minus values; and episode boundaries must reset the recursion, which a test with a terminal flag in the middle of the buffer checks.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. They are live-coding prompts of the kind used in ML coding rounds, where the interviewer watches for vectorization, numerical care, edge cases, and tests. Each answer states the approach and the traps; the code below implements each solution and checks it against a reference implementation.

**Q1. "Compute ROC AUC in $O(n\log n)$ without a library, handling ties."** Use the rank form of the Mann–Whitney statistic (Chapter 11, Q1): rank all scores together, assigning tied scores the average of their ranks, sum the ranks $R^+$ of the positives, and compute $\mathrm{AUC}=(R^+-n^+(n^++1)/2)/(n^+n^-)$. Sorting dominates the cost. The traps are ties (without average ranks, the result depends on the sort order, which matters for models that output many identical scores, such as trees or quantized models), degenerate inputs (all labels equal, where AUC is undefined and the function should raise an error rather than return a number), and integer overflow in other languages for large $n^+n^-$. A quadratic pairwise loop is acceptable only as a test oracle on small inputs.

**Q2. "Implement top-$`p`$ (nucleus) sampling for a batch of logits."** Assume each row has at least one finite logit and no NaN or positive infinity. Sort each row's logits in descending order, compute the softmax and its cumulative sum, and remove tokens whose cumulative probability before them already reaches $p$; this keeps the smallest set whose total probability reaches $p$ and always keeps the top token. Scatter the mask back to the original token order, set removed logits to $-\infty$, renormalize, and sample. Apply temperature before the softmax, and decide explicitly whether top-$`k`$ is applied before top-$`p`$, since the order changes the result. Traps are using "cumulative sum including the current token" in the mask, which removes the token that crosses the threshold and can remove everything when the top token alone exceeds $p$, and sampling with a float16 softmax, whose rounding can make probabilities sum to slightly more or less than one.

**Q3. "Implement beam search with a beam of width $B$ for a model that returns next-token log-probabilities."** Keep $B$ hypotheses with their cumulative log-probabilities. At each step, expand every hypothesis by all tokens, add the log-probabilities, flatten the $B\times V$ scores, and keep the top $B$; move hypotheses that emitted the end token to a finished list instead of expanding them. Stop when $B$ hypotheses have finished or a maximum length is reached, and rank finished hypotheses with length normalization (Chapter 33, Q5). Traps: at the first step all beams are identical, so without masking all but one, the beam fills with duplicates; finished hypotheses must not keep being extended; and comparing raw log-probabilities across lengths favours short outputs. The laboratory checks beam search against exhaustive search for a small model where the latter is feasible.

**Q4. "Train byte-pair encoding merges from a word-frequency table."** Represent each word as a tuple of symbols with an end-of-word marker and keep its frequency. Repeatedly count all adjacent symbol pairs weighted by word frequency, choose the most frequent pair, and replace it by a merged symbol in every word; record the merge. Encoding new text applies the merges in the learned order. The efficiency trap is recounting all pairs after every merge, which is $O(\text{merges}\times\text{corpus})$; production implementations update pair counts incrementally for the affected words only, with a priority queue. The correctness traps are merging overlapping occurrences incorrectly (in "aaa" the pair "aa" occurs once after merging left to right, not twice) and applying merges in the wrong order at encoding time. The laboratory trains merges on a toy corpus and verifies that encoding reproduces the training segmentation.

**Q5. "Merge the mean and variance computed on two shards of data without revisiting the data."** For shards with counts $n_a,n_b$, means $\bar x_a,\bar x_b$, and sums of squared deviations $M_a,M_b$, the combined statistics are $n=n_a+n_b$, $\delta=\bar x_b-\bar x_a$, $\bar x=\bar x_a+\delta n_b/n$, and $M=M_a+M_b+\delta^2n_an_b/n$, from which the variance is $M/n$ (or $`M/(n-1)`$). This parallel form of Welford's algorithm (Chan, Golub, and LeVeque, 1979) is numerically stable, unlike combining sums of squares (Chapter 6, Q5), and is associative, so it supports tree reductions across GPUs, which is how distributed batch normalization and metric aggregation compute statistics. The trap is averaging the shards' variances directly, which ignores the spread between shard means.

**Q6. "Implement logistic regression training with L2 regularization, vectorized, and test it."** Compute logits $z=Xw+b$, probabilities with a stable sigmoid, the loss as the mean of $\mathrm{softplus}(z)-yz$ (Chapter 6, Q3) plus $\tfrac\lambda2\Vert w\Vert^2$ (not penalizing the bias), and the gradient $X^\top(p-y)/n+\lambda w$ for the weights and the mean of $p-y$ for the bias. Use full-batch gradient descent with a step size below $4/(\lambda_{\max}(X^\top X)/n+4\lambda)$, since the logistic Hessian is at most $X^\top X/(4n)$, or L-BFGS. Tests: check the gradient by finite differences in float64, check that the loss decreases monotonically, and compare the solution with scikit-learn's at the same regularization, noting that scikit-learn's `C` is $1/(n\lambda)$ in this parametrization. The interviewer may then ask for the effect of feature scaling (Chapter 7, Q10) or of separable data (the short questions in Chapter 7).

```python
# Checks for the interview answers of this section.
import numpy as np, torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0); torch.manual_seed(0)

# Q1: rank-based AUC with ties.
def auc(scores, labels):
    labels = np.asarray(labels, bool); npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0: raise ValueError("AUC undefined with one class")
    r = rankdata(scores); return (r[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg)
s = np.round(rng.standard_normal(5000), 1); y = rng.random(5000) < 1 / (1 + np.exp(-2 * s))
print("Q1 rank AUC vs sklearn (with many ties):", round(auc(s, y), 10), round(roc_auc_score(y, s), 10))

# Q2: top-p sampling mask keeps the smallest set reaching p and always the top token.
def top_p_filter(logits, p):
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    if p == 1:
        return logits
    sorted_logits, order = torch.sort(logits, descending=True, dim=-1, stable=True)
    accumulated = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    before = torch.cat((torch.zeros_like(accumulated[..., :1]), accumulated[..., :-1]), dim=-1)
    retained = sorted_logits.masked_fill(before >= p, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, order, retained)

exact_boundary = torch.tensor([[0.5, 0.25, 0.25]], dtype=torch.float64).log()
assert torch.isfinite(top_p_filter(exact_boundary, 0.5)).tolist() == [[True, False, False]]
assert torch.isfinite(top_p_filter(exact_boundary, 0.75)).tolist() == [[True, True, False]]
assert torch.equal(top_p_filter(exact_boundary, 1.0), exact_boundary)
lg = torch.tensor([[3.0, 1.0, 0.5, 0.0, -1.0], [10.0, 0.0, 0.0, 0.0, 0.0]])
kept = torch.isfinite(top_p_filter(lg, 0.9)); print("Q2 kept tokens:", kept.int().tolist(), " probabilities:", torch.softmax(lg, -1).round(decimals=3).tolist())

# Q3: beam search equals exhaustive search on a tiny model when the beam is wide enough; length 3, vocab 4 + EOS.
V, EOS, L = 4, 4, 3; T = torch.log_softmax(torch.randn(V + 1, V + 1), -1)   # next-token log-probs given the previous token
def beam(B):
    beams = [((0,), 0.0)]; finished = []
    for _ in range(L):
        cand = [(seq + (t,), sc + T[seq[-1], t].item()) for seq, sc in beams for t in range(V + 1)]
        cand.sort(key=lambda c: -c[1]); beams = []
        for seq, sc in cand:
            if len(beams) == B: break
            (finished if seq[-1] == EOS else beams).append((seq, sc))
    finished += beams; return max(finished, key=lambda c: c[1])
import itertools
def exhaustive():
    best = None
    for n in range(1, L + 1):
        for toks in itertools.product(range(V + 1), repeat=n):
            if EOS in toks[:-1] or (n < L and toks[-1] != EOS): continue   # complete = ends with EOS, or reaches length L
            seq = (0,) + toks; sc = sum(T[seq[i], seq[i + 1]].item() for i in range(n))
            if best is None or sc > best[1]: best = (seq, sc)
    return best
print("Q3 best score with beam width 1, 3, 200 and by exhaustive search:", round(beam(1)[1], 4), round(beam(3)[1], 4), round(beam(200)[1], 4), round(exhaustive()[1], 4))

# Q4: BPE training on a toy corpus; encoding reproduces the training segmentation.
from collections import Counter
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
words = {tuple(w) + ("</w>",): f for w, f in corpus.items()}; merges = []
def merge_word(sym, pair):
    out, i = [], 0
    while i < len(sym):
        if i + 1 < len(sym) and (sym[i], sym[i + 1]) == pair: out.append(sym[i] + sym[i + 1]); i += 2
        else: out.append(sym[i]); i += 1
    return tuple(out)
for _ in range(10):
    pairs = Counter()
    for sym, f in words.items():
        for a, b in zip(sym, sym[1:]): pairs[(a, b)] += f
    best = max(pairs, key=pairs.get); merges.append(best); words = {merge_word(s, best): f for s, f in words.items()}
def encode(w):
    sym = tuple(w) + ("</w>",)
    for m in merges: sym = merge_word(sym, m)
    return sym
print("Q4 first merges:", merges[:4], " encode matches training:", all(encode(w) in words for w in corpus))
print("Q4 'aaa' with merge (a,a):", merge_word(("a", "a", "a"), ("a", "a")))

# Q5: parallel merge of mean and M2 equals the full computation.
xa, xb = rng.standard_normal(1000) + 5, rng.standard_normal(3000) * 2 - 1
na, nb = len(xa), len(xb); ma, mb = xa.mean(), xb.mean(); Ma, Mb = ((xa - ma) ** 2).sum(), ((xb - mb) ** 2).sum()
n = na + nb; d = mb - ma; mean = ma + d * nb / n; M = Ma + Mb + d * d * na * nb / n
allx = np.r_[xa, xb]; print("Q5 merged mean/var vs direct:", round(mean, 10), round(allx.mean(), 10), round(M / n, 10), round(allx.var(), 10), " naive average of variances:", round((xa.var() + xb.var()) / 2, 4))

# Q6: vectorized L2 logistic regression by gradient descent matches scikit-learn.
X = rng.standard_normal((500, 5)); yb = (rng.random(500) < 1 / (1 + np.exp(-(X @ [1, -2, 0.5, 0, 1])))).astype(float); lam = 0.01
w = np.zeros(5); b = 0.0; step = 1 / (np.linalg.eigvalsh(X.T @ X).max() / (4 * 500) + lam); losses = []
for _ in range(5000):
    z = X @ w + b; p = 1 / (1 + np.exp(-z)); losses.append(np.mean(np.logaddexp(0, z) - yb * z) + lam / 2 * w @ w)
    w -= step * (X.T @ (p - yb) / 500 + lam * w); b -= step * np.mean(p - yb)
sk = LogisticRegression(C=1 / (500 * lam), tol=1e-10, max_iter=10000).fit(X, yb)
print("Q6 max |w - sklearn|:", np.abs(w - sk.coef_[0]).max().round(5), " loss monotone:", bool(np.all(np.diff(losses) <= 1e-12)))
```

## Exercises

**Exercise 60.1.** Show that the optimal step for a forward difference is $h^\ast\sim\varepsilon^{1/2}$, and compare its best achievable error with the central difference.

*Solution.* The forward difference has truncation error $\frac h2\vert f''\vert$ and round-off error about $2\varepsilon\vert f\vert/h$. Minimizing $\frac h2\vert f''\vert+2\varepsilon\vert f\vert/h$ gives $h^\ast=2\sqrt{\varepsilon\vert f\vert/\vert f''\vert}\sim\varepsilon^{1/2}$ and an error of order $\varepsilon^{1/2}$, about $10^{-8}$ in float64, against $\varepsilon^{2/3}\approx10^{-11}$ for the central difference.

**Exercise 60.2.** A reference transcript has 100 words. The alignment with the hypothesis has 7 substitutions, 3 deletions, and 5 insertions. Compute the word error rate. Can WER exceed 100%?

*Solution.* $`\mathrm{WER}=(S+D+I)/N=(7+3+5)/100=15\%`$. Yes: insertions are not bounded by $N$, so a hypothesis much longer than the reference can have WER above 100%. Systems are compared with a paired bootstrap over utterances, because word errors within an utterance are correlated (Chapter 52).

**Exercise 60.3.** For the AR(1) process $X_t=\phi X_{t-1}+\epsilon_t$ with $\mathrm{Var}(\epsilon_t)=\sigma^2_\epsilon$, derive the stationary variance and the variance of the $h$-step forecast error.

*Solution.* Stationarity requires $\mathrm{Var}(X_t)=\mathrm{Var}(X_{t-1})=\sigma^2_X$, and independence of $\epsilon_t$ from $X_{t-1}$ gives $\sigma^2_X=\phi^2\sigma^2_X+\sigma^2_\epsilon$, so $\sigma^2_X=\sigma^2_\epsilon/(1-\phi^2)$ for $\vert\phi\vert<1$. The forecast is $\hat X_{t+h\mid t}=\phi^hX_t$, and the error $\sum_{j=0}^{h-1}\phi^j\epsilon_{t+h-j}$ has variance $\sigma^2_\epsilon(1-\phi^{2h})/(1-\phi^2)$, which approaches $\sigma^2_X$ as $h$ grows (Chapter 53).

**Exercise 60.4.** Show that the expected pinball loss $\mathbb{E}[\rho_\tau(Y-q)]$, with $\rho_\tau(u)=u(\tau-\mathbb{1}[u<0])$, is minimized by the $\tau$-quantile of $Y$.

*Solution.* $\mathbb{E}[\rho_\tau(Y-q)]=\tau\int_q^\infty(y-q)dF(y)+(1-\tau)\int_{-\infty}^q(q-y)dF(y)$. Differentiating with respect to $q$ gives $-\tau(1-F(q))+(1-\tau)F(q)=F(q)-\tau$, which vanishes at $F(q)=\tau$, and the loss is convex in $q$. Training outputs at $\tau=0.1$, 0.5, and 0.9 therefore estimates a median and an 80% interval without assuming Gaussian errors (Chapter 53).

**Exercise 60.5.** An off-policy evaluator uses the inverse-propensity estimate $\frac1n\sum_ir_i\thinspace \pi(a_i\mid x_i)/\mu(a_i\mid x_i)$. Why can it be unbiased but useless, and what are the remedies?

*Solution.* It is unbiased when the logging propensities $\mu$ are known and positive wherever $\pi$ acts. Its variance contains $`\mathbb{E}_\mu[(\pi/\mu)^2r^2]`$, which is huge when $\mu$ is small for actions that $\pi$ favours. Clipping the weights at $M$ trades bias for variance; self-normalized weights divide by $\sum_i\pi/\mu$; doubly robust estimators add a reward model $\hat r$ and use $\hat r$ plus a weighted correction of its residual, remaining consistent if either the propensities or the reward model are correct (Chapters 31 and 54).

**Exercise 60.6.** For Bayesian linear regression with prior $w\sim\mathcal{N}(0,\Sigma_0)$ and noise variance $\sigma^2$, write the posterior and the predictive distribution at $x_\ast$.

*Solution.* The posterior is Gaussian with $\Sigma_N^{-1}=\Sigma_0^{-1}+\sigma^{-2}X^\top X$ and $\mu_N=\sigma^{-2}\Sigma_NX^\top y$. The predictive distribution is $\mathcal{N}(x_\ast^\top\mu_N,\ \sigma^2+x_\ast^\top\Sigma_Nx_\ast)$. The first variance term is irreducible noise; the second is parameter uncertainty, which shrinks where the data constrain $w$ (Chapter 55).

**Exercise 60.7.** For a linear logit $w^\top x$ and perturbations with $\Vert\delta\Vert_\infty\le\epsilon$, find the worst-case change of the logit. Why does this matter in high dimension?

*Solution.* $\max_{\Vert\delta\Vert_\infty\le\epsilon}w^\top\delta=\epsilon\Vert w\Vert_1$, attained at $\delta=\epsilon\thinspace \mathrm{sign}(w)$ (Hölder's inequality and its equality case). $\Vert w\Vert_1$ grows with the dimension for weights of fixed typical size, so tiny per-coordinate changes add up to a large change of the logit, which is the linear explanation of adversarial examples (Chapter 57).

**Exercise 60.8.** In DP-SGD, per-example gradients are clipped to norm $C$. What happens if $C$ is much smaller than the typical gradient norm, and what if it is much larger?

*Solution.* If $C$ is much smaller, almost every gradient is clipped, the update becomes the mean of normalized gradient directions, magnitudes are lost, and the update is biased (examples with large gradients no longer count more). If $C$ is much larger, little is clipped but the noise, with standard deviation $\sigma C$, swamps the signal. $C$ is tuned jointly with the noise multiplier and the learning rate; a common heuristic sets it near the median gradient norm (Chapter 57).

**Exercise 60.9.** A retrieval model is trained with negatives sampled uniformly from the catalogue, but serves by ranking candidates produced by a popularity-biased retriever. What goes wrong, and how is it corrected?

*Solution.* The training negatives come from a different distribution than the competitors faced at serving time, so the model learns to beat random items, not the popular items it must rank against. In-batch negatives have the opposite bias, oversampling popular items as negatives, which the logQ correction removes by subtracting the log sampling probability from each logit. The remedies are to sample negatives from the serving candidate distribution or reweight by importance, and to evaluate on logged candidate sets (Chapter 54).

**Exercise 60.10.** Extend the layer library with an embedding layer with tied input and output weights, and derive its gradient.

*Solution.* The embedding maps token indices to rows $E_{t}$ of $E\in\mathbb{R}^{V\times D}$, and the output logits are $hE^\top$. The gradient of $E$ has two parts: from the output, $dE\mathrel{+}=dZ^\top h$, a dense $(V,D)$ matrix; from the input, a scatter-add of the incoming gradients into the rows of the tokens used, with repeated tokens accumulating. Implementing the scatter with plain assignment instead of addition, so that repeated tokens overwrite each other, is the classic bug; `np.add.at` performs an unbuffered addition.

**Exercise 60.11.** A vocabulary-parallel model returns the right loss when two shards have equal maximum logits. Its result changes when an identical set of logits is repartitioned across the two devices. The code subtracts each shard's own maximum and then adds the local exponential sums. What is missing?

*Solution.* The local sums have different scale factors. Either reduce the row maximum across all shards before exponentiating or multiply each sum based on a local maximum $m_r$ by $e^{m_r-m}$, where $m=\max_r m_r$. An empty or entirely masked shard contributes zero. Compare loss and gradient with the same vocabulary joined on one device, and test a target that moves between shards when you repartition the columns.

## Fundamentals and follow-up

### Implementation and gradient checks

**Fundamentals.** A scalar loss is $f(w)=w^2$ and an implementation reports gradient 2 at $w=3$. Is the result correct?

**Follow-up.** Design a finite-difference gradient test for a 1,000-parameter function that needs only two extra evaluations per direction.

### Worked solutions

**Fundamentals.** The analytical derivative is $2w=6$ there, so the reported value fails the check.

**Follow-up.** Choose a fixed unit vector $v$ in parameter space and compute the centered difference $(f(w+hv)-f(w-hv))/(2h)$ for a small positive $h$. Compare with the inner product of the implementation's gradient and $v$, which is the chain rule derivative along the line. Use several directions and try more than one step size to distinguish a bug from rounding or truncation error.

## Further reading

Squire and Trapp, "Using complex variables to estimate derivatives of real functions" (SIAM Review 1998), and Martins, Sturdza and Alonso, "The complex-step derivative approximation" (ACM TOMS 2003), for the complex step. Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, 2002), for rounding-error analysis.

Karpathy's *Neural Networks: Zero to Hero* lecture series and its micrograd and nanoGPT repositories, which build autograd and a GPT step by step. Stanford CS231n notes on backpropagation, gradient checking, and convolution as im2col, and the CS231n assignments, which require exactly these implementations. Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, 2002), for floating-point error, finite differences, and least squares. Nocedal and Wright, *Numerical Optimization*, chapter 8, on finite-difference derivative approximation. Ba, Kiros, and Hinton, "Layer normalization" (2016). Kingma and Ba, "Adam" (ICLR 2015), and Loshchilov and Hutter, "Decoupled weight decay regularization" (ICLR 2019). Dao et al., "FlashAttention" (NeurIPS 2022), for the blockwise attention backward pass. Hochreiter and Schmidhuber, "Long short-term memory" (1997), and Graves, *Supervised Sequence Labelling with Recurrent Neural Networks* (2012), for LSTM gradients. Breiman et al., *Classification and Regression Trees* (1984). Arthur and Vassilvitskii, "k-means++" (SODA 2007). Schulman et al., "High-dimensional continuous control using generalized advantage estimation" (ICLR 2016). Schulman, "Approximating KL divergence" (blog note, 2020). Ziegler et al., "Fine-tuning language models from human preferences" (2019). Huang et al., "The N+ implementation details of RLHF with PPO" (2024), on masking, normalization, and other details that decide whether RLHF code works. Zhang et al., *Dive into Deep Learning* ([B02](source:B02)), whose chapters implement most of these components from scratch in several frameworks.
