# Classical machine learning from scratch

In a coding interview, fitting a model is only part of the task. If you implement logistic regression, be ready to explain what the loss does to a confidently wrong prediction. If you implement a tree, show that the split search respects the minimum leaf size. A two-row example often tells you which assertion to write before you reach for a larger dataset.

The implementations in this chapter use NumPy for arithmetic. The tests use library implementations, closed forms and small exhaustive searches as independent checks. Run the existing lab blocks in order if you want to reproduce the full chapter. The standalone exercises give smaller cases you can also work by hand.

```python
import numpy as np
rng = np.random.default_rng(148)
```

## Linear regression three ways

Suppose you have $n$ examples, each with a measured outcome $y_i$ and a row of features $x_i^\top$. Stack the rows into a matrix $X$. To fit an intercept, append a column of ones so that the last entry of the weight vector $w$ is a constant added to every prediction. The vector of predictions is $Xw$. Write $`r_i=(Xw)_i-y_i`$ for the residual of example $i$. Least squares minimises the mean squared residual with a factor of $1/2$ that cancels when we differentiate:

```math
L(w)=\frac{1}{2n}\sum_{i=1}^{n}r_i^2,\qquad
\frac{\partial L}{\partial w_j}=\frac{1}{n}\sum_{i=1}^{n}r_i x_{ij}.
```

Stack the partial derivatives to get $\nabla L(w)=X^\top(Xw-y)/n$. Setting this vector to zero gives the normal equations $X^\top Xw=X^\top y$. They say that at a solution the residual is orthogonal to every feature column, including the column of ones if the model has an intercept.

There are three ways to solve the problem. Forming and solving the normal equations is direct, but it can magnify floating-point errors when feature columns almost repeat one another. If $X$ has independent columns, the ratio of its largest to smallest singular value is its condition number. The eigenvalues of $X^\top X$ are the squared singular values of $X$, so forming the normal equations squares that ratio. A QR decomposition or a singular-value decomposition works directly with $X$ and avoids that extra loss of accuracy. For a dense tall matrix with $d$ columns, these factorizations take order $nd^2$ work. A singular-value solver can also return the minimum-norm solution when some columns are redundant. Finally, a full gradient step uses two matrix–vector products, $Xw$ and $X^\top r$, and costs order $nd$. Iterative solvers are useful when the matrix is too large to factorise or when only matrix–vector products are cheap.

Ridge regression adds a penalty $\lambda \sum_{j=1}^{d-1}w_j^2/2$ for a positive strength $\lambda$, leaving the intercept unpenalised. Let $P$ be the diagonal matrix with ones for feature coefficients and a zero for the intercept. The penalty adds $\lambda Pw$ to the gradient. Multiply the resulting equation by $n$ to get $(X^\top X+n\lambda P)w=X^\top y$. This system has a unique solution with at least one observation. For any vector of coefficient changes $v$, its quadratic form is $\lVert Xv\rVert^2+n\lambda\sum_{j=1}^{d-1}v_j^2$. If the feature part of $v$ is nonzero, the penalty makes this positive. If only the intercept changes, the column of ones makes the first term positive. A library may define the squared-error term as a sum, in which case its penalty parameter is $n\lambda$ for the same fit.

```python
def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])

def ols_lstsq(X, y):
    return np.linalg.lstsq(add_bias(X), y, rcond=None)[0]

def ridge_closed(X, y, lam):
    Xb = add_bias(X); n, d = Xb.shape
    P = np.eye(d); P[-1, -1] = 0                      # do not penalise the intercept
    return np.linalg.solve(Xb.T @ Xb + n * lam * P, Xb.T @ y)

def linreg_gd(X, y, lr=None, steps=5000, lam=0.0):
    Xb = add_bias(X); n, d = Xb.shape
    if lr is None:                                    # 1 / L, with L the largest eigenvalue of X^T X / n
        lr = 1.0 / (np.linalg.eigvalsh(Xb.T @ Xb / n).max() + lam)
    w = np.zeros(d)
    for _ in range(steps):
        g = Xb.T @ (Xb @ w - y) / n
        g[:-1] += lam * w[:-1]
        w -= lr * g
    return w

X = rng.normal(size=(200, 3)) * [1.0, 3.0, 0.5]
w_true = np.array([2.0, -1.0, 0.5, 4.0])
y = add_bias(X) @ w_true + 0.1 * rng.normal(size=200)
w_ls = ols_lstsq(X, y)
assert np.allclose(w_ls, w_true, atol=0.05)
assert np.allclose(linreg_gd(X, y), w_ls, atol=1e-6)
assert np.allclose(linreg_gd(X, y, lam=0.3, steps=20000), ridge_closed(X, y, 0.3), atol=1e-6)
from sklearn.linear_model import Ridge
sk = Ridge(alpha=0.3 * len(X)).fit(X, y)              # scikit-learn's alpha multiplies the sum, not the mean
assert np.allclose(np.r_[sk.coef_, sk.intercept_], ridge_closed(X, y, 0.3), atol=1e-8)
print("linear regression ok")
```

**Follow-ups.** *Why standardise before gradient descent?* Features on different scales make $X^\top X$ ill-conditioned, so a learning rate chosen to be stable along steep directions may give very slow progress along flatter ones. Standardising can narrow that difference when the feature units are the main cause. *What does the closed form cost when* $`d=10^5`$? $O(nd^2+d^3)$ time and $O(d^2)$ memory, 80 GB for the matrix alone in float64, so use iterative methods (conjugate gradient, SGD). *What assumptions make the OLS standard errors valid?* Independent errors with constant variance (and normality for exact small-sample inference); with heteroscedasticity use robust (sandwich) standard errors (Chapter 4).

### Gradient descent as a linear dynamical system

The statements above about step sizes and conditioning follow from one line of algebra, which interviewers expect a candidate to produce when asked why a training run diverged after a small increase of the learning rate. Write $H=\frac1nX^\top X$ (the Hessian of $L$) and let $w^\ast$ be a least-squares solution, so that $X^\top Xw^\ast=X^\top y$. The gradient is then $\nabla L(w)=\frac1nX^\top(Xw-y)=H(w-w^\ast)$, and the error $e_t=w_t-w^\ast$ of gradient descent with step $\eta$ obeys

```math
e_{t+1}=e_t-\eta He_t=(I-\eta H)e_t,\qquad e_t=(I-\eta H)^te_0 .
```

If the columns of $X$ are independent, every eigenvalue of $H$ is positive. Write $\mu$ and $L$ for the smallest and largest. In the eigenbasis of $H$, each component of the error is multiplied by $1-\eta\lambda_i$ at every step. The iteration therefore converges for every starting point if and only if $\lvert1-\eta\lambda_i\rvert<1$ for all $i$, that is $0< \eta<2/L$, and its asymptotic contraction factor is $\rho(\eta)=\max(\lvert1-\eta L\rvert,\lvert1-\eta\mu\rvert)$. Two choices matter in practice. The safe step $\eta=1/L$ gives $\rho=1-1/\kappa$ with $\kappa=L/\mu$, so reducing the error by a factor $\epsilon$ takes about $\kappa\log(1/\epsilon)$ steps. The step that balances the two extreme eigenvalues, $1-\eta\mu=\eta L-1$, is $\eta^\ast=2/(L+\mu)$, with $\rho^\ast=(\kappa-1)/(\kappa+1)$, about twice as fast for large $\kappa$. Above $2/L$ the component along the top eigenvector grows geometrically, which is why the loss explodes abruptly rather than degrading gracefully. Two consequences are worth stating in an interview. Scaling features to similar ranges can reduce $\kappa$ when their units explain the imbalance. It cannot remove a linear dependence between columns. And the slow components are those along small eigenvalues, the directions of low variance in the data; stopping early leaves them near their initial value of zero, which is why early stopping behaves like ridge regression, whose closed form also shrinks precisely those directions (Chapter 7).

With redundant columns, $H$ also has zero eigenvalues. Those directions do not change under gradient descent. For $0< \eta<2/L$, the other components converge, so the limit is a least-squares solution whose component in the null space is determined by the starting weights. From zero, this is the minimum-norm solution. These results assume full-batch gradients and exact arithmetic. With stochastic gradients the error no longer converges to zero at a constant step but to a noise floor proportional to $\eta$, which is why stochastic gradient descent needs decreasing steps or averaging (Chapter 5). The laboratory builds a problem with $\kappa=222.1$ and checks the predicted contraction factor against the one measured over the last hundred of 400 steps. For $\eta=1/L$ the prediction is 0.99550 and the measurement is 0.99550, leaving an error of 0.50 after 400 steps; for $\eta=2/(L+\mu)$ both are 0.99104 and the error is 0.0995; and for $\eta=2.05/L$ both are exactly 1.05, and the error has grown to $6\times10^8$.

```python
# Gradient descent on least squares as a linear dynamical system.
gd_r = np.random.default_rng(1481)
gd_X = gd_r.normal(size=(500, 3)) * [1.0, 4.0, 0.25]
gd_X = add_bias(gd_X - gd_X.mean(0))                          # centred features: the intercept decouples
gd_y = gd_X @ np.array([1.0, -2.0, 3.0, 0.5]) + 0.3 * gd_r.normal(size=500)
gd_H = gd_X.T @ gd_X / len(gd_y); gd_eig = np.linalg.eigvalsh(gd_H)
gd_L, gd_mu = gd_eig.max(), gd_eig.min(); gd_kappa = gd_L / gd_mu
gd_wstar = np.linalg.lstsq(gd_X, gd_y, rcond=None)[0]
def gd_error_curve(eta, steps=400):
    w = np.zeros(4); errs = []
    for _ in range(steps):
        w = w - eta * gd_X.T @ (gd_X @ w - gd_y) / len(gd_y); errs.append(np.linalg.norm(w - gd_wstar))
    return np.array(errs)
print("condition number of X^T X / n: %.1f" % gd_kappa)
for gd_name, gd_eta in [("1/L", 1 / gd_L), ("2/(L+mu)", 2 / (gd_L + gd_mu)), ("2.05/L", 2.05 / gd_L)]:
    gd_e = gd_error_curve(gd_eta)
    gd_measured = (gd_e[-1] / gd_e[-101]) ** (1 / 100)       # asymptotic contraction per step
    gd_pred = max(abs(1 - gd_eta * gd_L), abs(1 - gd_eta * gd_mu))
    assert abs(gd_measured - gd_pred) < 1e-6
    print("step %-9s predicted factor %.5f, measured %.5f, error after 400 steps %.2e" % (gd_name, gd_pred, gd_measured, gd_e[-1]))
assert abs(max(abs(1 - 2 / (gd_L + gd_mu) * gd_L), 0) - (gd_kappa - 1) / (gd_kappa + 1)) < 1e-12
```

## Logistic regression with gradient descent and Newton's method

**Derivation.** For labels $y_i\in\lbrace0,1\rbrace$ and $p_i=\sigma(x_i^\top w)$ with $\sigma(z)=1/(1+e^{-z})$, the negative log-likelihood is

```math
L(w)=-\frac1n\sum_{i=1}^n\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big].
```

Let $X$ have one row $x_i^\top$ per training example, with a final column of ones when there is an intercept. Write $z_i=x_i^\top w$. Since $p_i=\sigma(z_i)$ and $\sigma'(z_i)=p_i(1-p_i)$, differentiating one example's loss with respect to its logit gives

```math
-y_i(1-p_i)+(1-y_i)p_i=p_i-y_i.
```

The derivative of the logit with respect to $w$ is $x_i$. Taking the average over rows gives $\nabla L=X^\top(p-y)/n$. Differentiating again, each row contributes $p_i(1-p_i)x_i x_i^\top/n$. Hence the Hessian is $H=X^\top S X/n$, with diagonal $S_{ii}=p_i(1-p_i)$. For any direction $v$, the quadratic form is $v^\top H v=\sum_i S_{ii}(x_i^\top v)^2/n\ge0$. This proves convexity. It is positive for every nonzero $v$ when $X$ has full column rank and all probabilities lie strictly between zero and one.

Newton's method uses the local quadratic approximation $L(w-\Delta)\approx L(w)-\nabla L(w)^\top\Delta+\Delta^\top H\Delta/2$. Minimise that quadratic by setting its derivative with respect to $\Delta$ to zero. This gives $H\Delta=\nabla L(w)$, a linear system you solve before subtracting $\Delta$ from $w$.

Two different problems can spoil the fit. First, if the first two features are identical, the change $v=(1,-1,0,\ldots)^\top$ leaves every logit unchanged. Then $Xv=0$ and $Hv=0$, so the Newton system is singular. The unregularised routine checks for independent columns before iterating. Second, even independent columns can produce perfect separation. Suppose $t_i=(2y_i-1)x_i^\top w>0$ for every example. Replacing $w$ by $aw$ changes example $i$'s loss to $\log(1+e^{-a t_i})$. For every finite $a>0$, increasing $a$ lowers that positive loss, and the losses approach zero as $a$ tends to infinity. The model can fit the labels ever more confidently without reaching finite optimal coefficients. The fixed-iteration Newton routine does not detect separation. Its unregularised use assumes a finite solution. [Albert and Anderson, On the Existence of Maximum Likelihood Estimates in Logistic Regression Models](https://doi.org/10.1093/biomet/71.1.1)

A positive squared-weight penalty on the slopes fixes the duplicate-feature direction and keeps the slopes bounded. With both labels present, an unbounded intercept would still force one label's loss to rise, so the penalised problem has a finite minimum. When all labels agree, an unpenalised intercept can run to infinity even when the slopes are penalised. The code checks that both classes are present. For numerical stability, it evaluates the two label losses as $\log(1+e^{-z})$ and $\log(1+e^z)$ with `np.logaddexp`. The curvature uses $\sigma(z)\sigma(-z)$ so it avoids subtracting a probability close to one from one. At extreme scores, even these expressions can round a curvature contribution to zero. A general-purpose solver can additionally damp Newton steps or use a line search.

```python
def sigmoid(z):
    e = np.exp(-np.abs(z))                        # never overflows: |z| is non-negative
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))

def logistic_loss(w, Xb, y, lam=0.0):
    z = Xb @ w
    nll = np.mean(y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z))
    return nll + 0.5 * lam * np.sum(w[:-1] ** 2)

def logistic_grad(w, Xb, y, lam=0.0):
    z = Xb @ w
    residual = (1 - y) * sigmoid(z) - y * sigmoid(-z)
    g = Xb.T @ residual / len(y)
    g[:-1] += lam * w[:-1]
    return g

def logistic_gd(X, y, lr=0.5, steps=3000, lam=0.0):
    Xb = add_bias(X); w = np.zeros(Xb.shape[1])
    for _ in range(steps):
        w -= lr * logistic_grad(w, Xb, y, lam)
    return w

def logistic_newton(X, y, lam=0.0, iters=25):
    if lam < 0:
        raise ValueError("regularization must be nonnegative")
    if not (np.any(y == 0) and np.any(y == 1)):
        raise ValueError("both labels are required with an unpenalized intercept")
    Xb = add_bias(X)
    n, d = Xb.shape
    if lam == 0 and np.linalg.matrix_rank(Xb) < d:
        raise ValueError("unregularized Newton requires full column rank")
    w = np.zeros(d)
    P = np.eye(d)
    P[-1, -1] = 0
    for _ in range(iters):
        z = Xb @ w
        curvature = sigmoid(z) * sigmoid(-z)
        H = (Xb * curvature[:, None]).T @ Xb / n + lam * P
        w -= np.linalg.solve(H, logistic_grad(w, Xb, y, lam))
    return w

Xc = rng.normal(size=(400, 2)); wc = np.array([1.5, -2.0, 0.3])
yc = (rng.random(400) < sigmoid(add_bias(Xc) @ wc)).astype(float)
w_newton = logistic_newton(Xc, yc, lam=0.01)
w_gd = logistic_gd(Xc, yc, lam=0.01, steps=20000)
assert np.allclose(w_newton, w_gd, atol=1e-4)
from sklearn.linear_model import LogisticRegression
sk = LogisticRegression(C=1 / (0.01 * len(Xc)), tol=1e-12, max_iter=10000).fit(Xc, yc)
assert np.allclose(np.r_[sk.coef_[0], sk.intercept_], w_newton, atol=1e-4)
# gradient check
w0 = rng.normal(size=3); Xb = add_bias(Xc); e = 1e-6
num = np.array([(logistic_loss(w0 + e * u, Xb, yc, 0.1) - logistic_loss(w0 - e * u, Xb, yc, 0.1)) / (2 * e) for u in np.eye(3)])
assert np.allclose(num, logistic_grad(w0, Xb, yc, 0.1), atol=1e-7)
# separable data: the unregularised norm keeps growing
Xs = np.r_[rng.normal(-3, 0.5, (50, 1)), rng.normal(3, 0.5, (50, 1))]; ys = np.r_[np.zeros(50), np.ones(50)]
norms = [np.linalg.norm(logistic_gd(Xs, ys, steps=s)) for s in (100, 1000, 10000)]
assert norms[0] < norms[1] < norms[2]
duplicated = np.column_stack((Xc[:, 0], Xc[:, 0]))
try:
    logistic_newton(duplicated, yc)
except ValueError:
    pass
else:
    raise AssertionError("the unregularized fit requires independent columns")
stable_fit = logistic_newton(duplicated, yc, lam=0.01)
assert np.all(np.isfinite(stable_fit))
assert np.isclose(stable_fit[0], stable_fit[1])
regularized = logistic_newton(Xs, ys, lam=0.1)
assert np.all(np.isfinite(regularized))
assert np.linalg.norm(logistic_grad(regularized, add_bias(Xs), ys, 0.1)) < 1e-8
with np.errstate(over="raise"):
    extremes = sigmoid(np.array([-1000.0, 1000.0]))           # no overflow warning, correct limits
assert extremes[0] == 0.0 and extremes[1] == 1.0
confident_X = np.ones((1, 1))
confident_weight, confident_label = np.array([40.0]), np.array([1.0])
assert logistic_loss(confident_weight, confident_X, confident_label) > 0
assert logistic_grad(confident_weight, confident_X, confident_label)[0] < 0
print("logistic regression ok; separable-data weight norms:", np.round(norms, 2))
```

### Softmax regression and the identifiability of its parameters

Binary logistic regression assigns one score to a two-class decision. For $K$ classes, give each class its own score, called a logit. For example $i$, the logit for class $k$ is $z_{ik}=x_i^\top w_k$, where $w_k$ is column $k$ of the weight matrix $W$. Stack the scores into $Z=XW$. The softmax probability of class $k$ is $p_{ik}=e^{z_{ik}}/\sum_{j=1}^{K}e^{z_{ij}}$.

For one example with label $y$, drop the example index. The negative log probability of the true class is $\ell=\log\sum_j e^{z_j}-z_y$. Differentiating the logarithm with respect to the $k$-th score gives $e^{z_k}/\sum_j e^{z_j}=p_k$. The term $-z_y$ contributes $-1$ only for the true class. Thus $\partial \ell/\partial z_k=p_k-\mathbb{1}[k=y]$, where the indicator is one when the condition is true and zero otherwise. For the gradient of $W$, a unit change in the coefficient for feature $j$ and class $k$ changes example $i$'s score by $x_{ij}$. Averaging over examples gives $\nabla_W L=X^\top(P-Y)/n$, with $P$ the matrix of probabilities and $Y_{ik}=\mathbb{1}[k=y_i]$.

Subtract the largest logit in each row before exponentiating. If the shifted scores are $s_k=z_k-\max_j z_j$, the expression $\log \sum_j e^{s_j}-s_y$ gives the same loss. Every exponential is at most one, and at least one is exactly one. Even if the probability of the true class rounds to zero, its shifted score still enters the loss directly.

The parameters are not identified. Adding the same vector $c\in\mathbb{R}^d$ to every column of $W$ adds $x_i^\top c$ to every logit of example $i$, which cancels in the softmax, so $W$ and $W+c\mathbf{1}^\top$ give identical probabilities and identical loss. The minimiser of the unpenalised loss, when it exists, is therefore a whole affine family, and the Hessian is singular along it: for one example the Hessian with respect to the logits is $\mathrm{diag}(p)-pp^\top$, whose rows sum to zero, so $\mathbf{1}$ is in its null space. This has three practical consequences. First, Newton's method cannot use the plain inverse of the Hessian; the usual fixes are to fix one class's weights at zero (the $K-1$ "reference class" parameterisation of multinomial logit models in statistics) or to add an $\ell_2$ penalty. Second, the gradient has zero row sums, $\nabla_WL\thinspace\mathbf{1}=\frac1nX^\top(P-Y)\mathbf{1}=0$, because each row of $P-Y$ sums to zero; gradient descent started from $W=0$ therefore keeps $W\mathbf{1}=0$ for ever and selects one member of the family, which is also a useful assertion in tests. Third, with a penalty $\frac\lambda2\lVert W\rVert^2$ on all $K$ columns (the symmetric parameterisation used by scikit-learn), the optimum satisfies $W\mathbf{1}=0$: for any $W$, replacing it by $W-\frac1KW\mathbf{1}\mathbf{1}^\top$ leaves the loss unchanged and strictly reduces the penalty unless $W\mathbf{1}=0$ already. The penalised weights are then unique and comparable with a library's, while an unpenalised intercept is still identified only up to a common shift, so tests compare probabilities rather than intercepts.

A safe step size follows from Böhning's bound on the Hessian, $\mathrm{diag}(p)-pp^\top\preceq\frac12(I-\frac1K\mathbf{1}\mathbf{1}^\top)$, which gives a curvature of at most $\frac12\lambda_{\max}(X^\top X/n)$ plus the penalty. One-versus-rest instead trains $K$ binary classifiers; it does not produce coherent probabilities and can leave regions where no classifier is confident. The laboratory trains softmax regression by gradient descent on three Gaussian classes with $\lambda=0.01$ and compares it with scikit-learn's multinomial logistic regression at the same penalty: the probabilities agree to $5.4\times10^{-8}$ and the penalised weights to $1.2\times10^{-7}$, the row sums of the learned $W$ are $3\times10^{-14}$, and the loss and the zero row sums of the gradient are unchanged when a random vector is added to every column.

```python
# Softmax regression, the zero-sum gradient and shift invariance.
sm_r = np.random.default_rng(1482)
sm_X = np.r_[sm_r.normal([0, 0], 1.0, (120, 2)), sm_r.normal([3, 1], 1.0, (100, 2)), sm_r.normal([1, 3], 1.0, (80, 2))]
sm_y = np.r_[np.zeros(120, int), np.ones(100, int), 2 * np.ones(80, int)]
def softmax_rows(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)
def softmax_loss_grad(W, Xb, Y, lam):
    logits = Xb @ W
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    denominator = exp_logits.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(denominator)
    P = exp_logits / denominator
    n = len(Xb)
    loss = -np.mean(np.sum(Y * log_probs, axis=1)) + 0.5 * lam * np.sum(W[:-1] ** 2)
    G = Xb.T @ (P - Y) / n; G[:-1] += lam * W[:-1]
    return loss, G

extreme_scores = np.array([[1000.0, 0.0, -1000.0]])
extreme_X = np.ones((1, 1))
extreme_target = np.array([[0.0, 0.0, 1.0]])
with np.errstate(divide="raise", invalid="raise", over="raise"):
    extreme_loss, extreme_grad = softmax_loss_grad(extreme_scores, extreme_X, extreme_target, 0.0)
assert extreme_loss == 2000.0
assert np.array_equal(extreme_grad, [[1.0, 0.0, -1.0]])

def softmax_regression(X, y, K, lam=0.0, lr=1.0, steps=20000):
    Xb = add_bias(X); W = np.zeros((Xb.shape[1], K)); Y = np.eye(K)[y]
    for _ in range(steps):
        W -= lr * softmax_loss_grad(W, Xb, Y, lam)[1]
    return W
sm_W = softmax_regression(sm_X, sm_y, 3, lam=0.01)
from sklearn.linear_model import LogisticRegression
sm_sk = LogisticRegression(C=1 / (0.01 * len(sm_X)), tol=1e-12, max_iter=20000).fit(sm_X, sm_y)
sm_P_ours = softmax_rows(add_bias(sm_X) @ sm_W); sm_P_sk = sm_sk.predict_proba(sm_X)
assert np.abs(sm_P_ours - sm_P_sk).max() < 1e-6
assert np.abs(sm_W[:-1] - sm_sk.coef_.T).max() < 1e-5        # penalised weights are identified
assert np.abs(sm_W.sum(1)).max() < 1e-10                       # gradient descent from zero keeps sum_k w_k = 0
sm_Xb = add_bias(sm_X); sm_Y = np.eye(3)[sm_y]; sm_W0 = sm_r.normal(size=(3, 3))
sm_shift = sm_W0 + sm_r.normal(size=(3, 1))                    # add the same vector to every class column
assert abs(softmax_loss_grad(sm_W0, sm_Xb, sm_Y, 0)[0] - softmax_loss_grad(sm_shift, sm_Xb, sm_Y, 0)[0]) < 1e-12
assert np.abs(softmax_loss_grad(sm_W0, sm_Xb, sm_Y, 0)[1].sum(1)).max() < 1e-12
print("softmax regression: max |P - sklearn| %.1e, max |W - sklearn| %.1e, row sums of W %.1e"
      % (np.abs(sm_P_ours - sm_P_sk).max(), np.abs(sm_W[:-1] - sm_sk.coef_.T).max(), np.abs(sm_W.sum(1)).max()))
```

**Follow-ups.** *Why not use squared error for classification?* Composed with the sigmoid, squared error is non-convex in $w$ and has vanishing gradients for confidently wrong predictions; cross-entropy is convex and its gradient $p-y$ does not vanish when the prediction is wrong. *How do you handle class imbalance?* Weight the loss terms by inverse class frequency, resample, or keep the loss and move the decision threshold; reweighting changes calibration, so recalibrate if probabilities are used (Chapter 11).


### Interview follow-up on underflow and shift invariance

A three-class classifier emits logits $[1000,0,-1000]$, with the third class as the label. Find the loss and all three score gradients to floating-point accuracy. Then explain what happens if every logit rises by 500.

Subtract the maximum score to get $[0,-1000,-2000]$. In float64, the exponential of each negative score rounds to zero, so the sum of exponentials is one and its logarithm is zero. The true class has shifted score $-2000$, giving a loss of $0-(-2000)=2000$. The probabilities round to $[1,0,0]$, so subtracting the one-hot label $[0,0,1]$ gives a gradient of $[1,0,-1]$. Gradient descent can lower the first score and raise the third even though the third probability rounded to zero. Adding 500 to every score also adds 500 to the maximum, so the shifted scores, loss and gradient stay the same.

```python
import math

for logits in ([1000.0, 0.0, -1000.0], [1500.0, 500.0, -500.0]):
    shifted = [score - max(logits) for score in logits]
    weights = [math.exp(score) for score in shifted]
    denominator = sum(weights)
    loss = math.log(denominator) - shifted[2]
    gradient = [weight / denominator - (k == 2) for k, weight in enumerate(weights)]
    assert loss == 2000.0
    assert gradient == [1.0, 0.0, -1.0]
```

## Linear support vector machine

**Derivation.** The soft-margin SVM minimises $\frac{\lambda}{2}\lVert w\rVert^2+\frac1n\sum_i\max(0,1-y_i(w^\top x_i+b))$ with $y_i\in\lbrace-1,+1\rbrace$: the hinge loss is zero for points beyond the margin and grows linearly inside it. The objective is convex but not differentiable at the hinge; a subgradient of the hinge term is $-y_ix_i$ when $y_i(w^\top x_i+b)<1$ and 0 otherwise. **Pegasos** runs stochastic subgradient descent with step $\eta_t=1/(\lambda t)$, which converges at rate $O(1/(\lambda t))$ for this strongly convex objective. Only points on or inside the margin (the support vectors) affect the solution, which is why SVMs are robust to points far from the boundary.

**Kernels.** The dual problem depends on the data only through inner products $x_i^\top x_j$; replacing them by a kernel $k(x_i,x_j)$ gives a non-linear classifier $f(x)=\sum_i\alpha_iy_ik(x_i,x)+b$ (Chapter 8). Kernel SVMs cost $O(n^2)$ memory for the kernel matrix and between $O(n^2)$ and $O(n^3)$ time, which limits them to tens of thousands of points without approximations (random features, Nyström).

```python
def svm_pegasos(X, y, lam=0.01, epochs=60, seed=0):
    r = np.random.default_rng(seed); Xb = add_bias(X); n, d = Xb.shape
    w = np.zeros(d); t = 0
    for _ in range(epochs):
        for i in r.permutation(n):
            t += 1; eta = 1.0 / (lam * t)
            margin = y[i] * (Xb[i] @ w)
            reg = lam * np.r_[w[:-1], 0.0]
            w -= eta * (reg - (y[i] * Xb[i] if margin < 1 else 0))
    return w

def svm_objective(w, X, y, lam):
    Xb = add_bias(X)
    return 0.5 * lam * np.sum(w[:-1] ** 2) + np.mean(np.maximum(0, 1 - y * (Xb @ w)))

Xv = np.r_[rng.normal([-1.5, -1.0], 1.0, (150, 2)), rng.normal([1.5, 1.0], 1.0, (150, 2))]
yv = np.r_[-np.ones(150), np.ones(150)]
w_svm = svm_pegasos(Xv, yv)
from sklearn.svm import LinearSVC
# compare objective values with a precise solver of the same objective (squared-norm penalty, hinge loss)
ref = LinearSVC(C=1 / (0.01 * len(Xv)), loss="hinge", tol=1e-8, max_iter=200000, intercept_scaling=100).fit(Xv, yv)
w_ref = np.r_[ref.coef_[0], ref.intercept_]
assert svm_objective(w_svm, Xv, yv, 0.01) <= svm_objective(w_ref, Xv, yv, 0.01) + 0.01
acc = np.mean(np.sign(add_bias(Xv) @ w_svm) == yv)
assert acc > 0.9
print("linear SVM ok: accuracy %.3f, objective %.4f vs reference %.4f" % (acc, svm_objective(w_svm, Xv, yv, 0.01), svm_objective(w_ref, Xv, yv, 0.01)))
```

**Follow-ups.** *Logistic regression or SVM?* Both are linear classifiers with convex losses; logistic regression gives calibrated probabilities and uses every point, the SVM gives a maximum-margin boundary that depends only on support vectors and no probabilities without extra calibration. *What does $`C`$ (or $`\lambda`$) do?* Large $C$ (small $\lambda$) penalises margin violations heavily and fits the training data closely; small $C$ widens the margin and regularises.

## Kernel SVMs by sequential minimal optimisation

Pegasos solves the primal problem and so only fits linear SVMs (or kernel SVMs through an explicit feature map). A kernel SVM is trained through its dual, and the question "implement an RBF SVM without libraries" is a question about solving that dual. Chapter 8 derives it; with $Q_{ij}=y_iy_jk(x_i,x_j)$ it is the quadratic programme

```math
\min_\alpha f(\alpha)=\frac12\alpha^\top Q\alpha-\mathbf{1}^\top\alpha\quad\text{subject to}\quad y^\top\alpha=0,\quad 0\le\alpha_i\le C,
```

and the classifier is $f(x)=\sum_iy_i\alpha_ik(x_i,x)-\rho$. $Q$ is positive semi-definite because the kernel is, so the problem is convex, but $Q$ has $n^2$ entries, and general-purpose quadratic-programming solvers need $O(n^3)$ time and $O(n^2)$ memory.

**Why two variables at a time.** Coordinate descent would change one multiplier at a time, but the equality constraint $\sum_iy_i\alpha_i=0$ forbids it: changing $\alpha_i$ alone leaves the feasible set. The smallest working set is two multipliers, moved along the direction $d$ with $d_i=y_i$, $d_j=-y_j$ and zero elsewhere, which keeps $y_i\alpha_i+y_j\alpha_j$ constant. This is Platt's sequential minimal optimisation (SMO, 1998). Along this direction, with $G=\nabla f(\alpha)=Q\alpha-\mathbf{1}$,

```math
f(\alpha+td)=f(\alpha)-t\big((-y_iG_i)-(-y_jG_j)\big)+\frac{t^2}{2}\big(K_{ii}+K_{jj}-2K_{ij}\big),
```

using $d^\top Qd=Q_{ii}+Q_{jj}-2y_iy_jQ_{ij}=K_{ii}+K_{jj}-2K_{ij}$. The curvature $K_{ii}+K_{jj}-2K_{ij}=\lVert\phi(x_i)-\phi(x_j)\rVert^2$ is non-negative and is zero only if the two points coincide in feature space, which an implementation must guard against (here it is replaced by $10^{-12}$). The unconstrained minimiser is $t=\big((-y_iG_i)-(-y_jG_j)\big)/(K_{ii}+K_{jj}-2K_{ij})$, which is then clipped so that both multipliers stay in $[0,C]$: $\alpha_i+y_it\le C$ or $\ge0$ and $\alpha_j-y_jt\ge0$ or $\le C$, depending on the labels. After the step only two columns of $Q$ are needed to update the whole gradient, $G\leftarrow G+Q_{:,i}\Delta\alpha_i+Q_{:,j}\Delta\alpha_j$, so an iteration costs $O(n)$ arithmetic plus the computation of two kernel columns, $O(nd)$.

**Which pair, and when to stop.** The first-order gain of the pair $(i,j)$ is $(-y_iG_i)-(-y_jG_j)$, and moving in the direction $d$ is feasible only if $\alpha_i$ can move by $+y_i$ and $\alpha_j$ by $-y_j$. Define $I_{\mathrm{up}}=\lbrace t:\alpha_t< C,y_t=1\text{ or }\alpha_t>0,y_t=-1\rbrace$ and $I_{\mathrm{low}}=\lbrace t:\alpha_t< C,y_t=-1\text{ or }\alpha_t>0,y_t=1\rbrace$, and $m(\alpha)=\max_{t\in I_{\mathrm{up}}}-y_tG_t$, $M(\alpha)=\min_{t\in I_{\mathrm{low}}}-y_tG_t$. Every feasible direction of this polytope is a non-negative combination of such two-coordinate directions, so a feasible $\alpha$ is optimal exactly when no feasible pair has positive gain, $m(\alpha)\le M(\alpha)$; this is the KKT condition of the dual in a form that can be checked in $O(n)$ (Keerthi et al., 2001). The *maximal violating pair* takes $i$ attaining $m$ and $j$ attaining $M$, and the algorithm stops when $m-M< \varepsilon$ (libsvm uses $\varepsilon=10^{-3}$ by default). With this choice SMO terminates in a finite number of iterations for any $\varepsilon>0$ (Keerthi and Gilbert, 2002). LIBSVM's default selects $j$ by second-order information instead, maximising the guaranteed decrease $\mathrm{gain}^2/\mathrm{curvature}$ over $I_{\mathrm{low}}$, which needs fewer iterations (Fan, Chen and Lin, 2005).

**The bias.** If $0< \alpha_t< C$, the KKT conditions give $y_tf(x_t)=1$. Since $`(Q\alpha)_t=y_t(f(x_t)+\rho)`$, the gradient satisfies $G_t=y_t\rho$. Average $y_tG_t$ over the free multipliers. If none are free, $m$ and $M$ bound $-\rho$ because they were defined using $-y_tG_t$. Choose $\rho=-(m+M)/2$, as in the listing.

**Cost and engineering.** The number of iterations grows between linearly and quadratically with $n$ in practice. Precomputing the kernel matrix needs $O(n^2)$ memory, 800 MB for $n=10^4$ in float64; libsvm instead keeps a least-recently-used cache of kernel columns, and "shrinking" temporarily removes multipliers that sit at a bound and are unlikely to move, which shortens each iteration. Prediction costs $O(n_{\mathrm{SV}}d)$ per point, which is why the number of support vectors matters in deployment. For large $n$ the practical alternatives are approximate feature maps (random Fourier features, Nyström) followed by a linear solver (Chapter 8).

The laboratory implements SMO with maximal-violating-pair selection and runs it to $\varepsilon=10^{-8}$ on 300 points of two noisy moons with an RBF kernel ($\gamma=2$, $C=1$), and compares it with scikit-learn's `SVC`, which wraps libsvm, run at tolerance $10^{-10}$. SMO stopped after 870 iterations with a final violation of $9\times10^{-9}$. It found 88 support vectors, 66 of them at the bound $C$ (the margin violators, typical of overlapping classes). The multipliers agreed with libsvm's to $7.7\times10^{-7}$, the intercept to $1.1\times10^{-9}$, the decision function on 400 new points to $1.2\times10^{-7}$, and the dual objective to all printed digits ($-69.108735$ in the minimisation form).

```python
# A kernel SVM solved by sequential minimal optimisation, checked against libsvm.
def rbf_kernel(A, B, gamma):
    d2 = np.maximum((A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)[None], 0)
    return np.exp(-gamma * d2)

def smo(K, y, C, tol=1e-8, max_iter=200_000):
    """Minimise 1/2 a^T Q a - 1^T a with Q = (y y^T) * K, subject to y^T a = 0 and 0 <= a <= C."""
    n = len(y); a = np.zeros(n); G = -np.ones(n); Q = (y[:, None] * y[None]) * K
    for it in range(max_iter):
        yG = -y * G
        up = ((y > 0) & (a < C)) | ((y < 0) & (a > 0))           # a_t can move in the direction +y_t
        low = ((y > 0) & (a > 0)) | ((y < 0) & (a < C))          # a_t can move in the direction -y_t
        i = np.argmax(np.where(up, yG, -np.inf)); j = np.argmin(np.where(low, yG, np.inf))
        gap = yG[i] - yG[j]                                      # KKT violation of the maximal violating pair
        if gap < tol: break
        curv = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = min(gap / curv, C - a[i] if y[i] > 0 else a[i], a[j] if y[j] > 0 else C - a[j])
        di, dj = y[i] * t, -y[j] * t                             # keeps y_i a_i + y_j a_j fixed
        a[i] += di; a[j] += dj
        G += Q[:, i] * di + Q[:, j] * dj
    free = (a > 1e-12) & (a < C - 1e-12)
    rho = np.mean(y[free] * G[free]) if free.any() else -(yG[i] + yG[j]) / 2
    return a, rho, it, gap

from sklearn.datasets import make_moons
from sklearn.svm import SVC
svm_X, svm_lab = make_moons(300, noise=0.25, random_state=3); svm_y = 2.0 * svm_lab - 1
svm_C, svm_gamma = 1.0, 2.0
svm_K = rbf_kernel(svm_X, svm_X, svm_gamma)
svm_a, svm_rho, svm_iters, svm_gap = smo(svm_K, svm_y, svm_C)
svm_ref = SVC(C=svm_C, kernel="rbf", gamma=svm_gamma, tol=1e-10).fit(svm_X, svm_y)
svm_a_ref = np.zeros(len(svm_y)); svm_a_ref[svm_ref.support_] = np.abs(svm_ref.dual_coef_[0])
svm_dual = lambda a: 0.5 * a @ ((svm_y[:, None] * svm_y[None]) * svm_K) @ a - a.sum()
svm_grid = np.random.default_rng(1483).uniform(-1.5, 2.5, (400, 2))
svm_f = rbf_kernel(svm_grid, svm_X, svm_gamma) @ (svm_y * svm_a) - svm_rho
assert np.abs(svm_a - svm_a_ref).max() < 1e-5 and abs(-svm_rho - svm_ref.intercept_[0]) < 1e-5
assert np.abs(svm_f - svm_ref.decision_function(svm_grid)).max() < 1e-5
assert abs(svm_dual(svm_a) - svm_dual(svm_a_ref)) < 1e-8
bound_X = np.array([[0.0], [0.1], [4.0], [6.0]])
bound_y = np.array([1.0, 1.0, -1.0, -1.0])
bound_C = 0.1
bound_K = rbf_kernel(bound_X, bound_X, 1.0)
bound_a, bound_rho, _, _ = smo(bound_K, bound_y, bound_C)
bound_ref = SVC(C=bound_C, kernel="rbf", gamma=1.0, tol=1e-10).fit(bound_X, bound_y)
assert np.allclose(bound_a, bound_C) and abs(bound_rho) > 1e-3
assert np.isclose(-bound_rho, bound_ref.intercept_[0], atol=1e-7)
n_sv, n_bound = int((svm_a > 1e-8).sum()), int((svm_a > svm_C - 1e-8).sum())
print("SMO: %d iterations, final violation %.1e; %d support vectors (%d at C); max |alpha - libsvm| %.1e, "
      "|b - libsvm| %.1e, max decision difference %.1e, dual objective %.6f vs %.6f"
      % (svm_iters, svm_gap, n_sv, n_bound, np.abs(svm_a - svm_a_ref).max(), abs(-svm_rho - svm_ref.intercept_[0]),
         np.abs(svm_f - svm_ref.decision_function(svm_grid)).max(), svm_dual(svm_a), svm_dual(svm_a_ref)))
```

## Decision trees, random forests and gradient boosting

In a classification tree, an internal node asks a yes-or-no question such as “is income at most this threshold?” Its children receive the two groups of rows. A leaf returns the class proportions among its rows. Let $p_k$ be the proportion of rows in class $k$. The Gini impurity $G=1-\sum_k p_k^2$ is the probability that two independent labels drawn from the node's class distribution differ. A single-class node has impurity zero. Entropy is another measure of uncertainty, $H=-\sum_k p_k\log p_k$, where a zero class proportion contributes zero.

A split should reduce impurity for an average row. If the parent has $n$ rows and the children have $n_L$ and $n_R$, the weighted child impurity is $(n_L/n)G_L+(n_R/n)G_R$. The gain is the parent impurity minus this weighted average. Sorting the rows by one feature lets you inspect candidate splits in one sweep. Move one row at a time from the right counts to the left counts. Score a threshold only between distinct adjacent values, and only if both children meet the minimum leaf size. With a fixed number of classes, sorting and sweeping costs $O(dn\log n)$ for $d$ features at the current node. Stop when depth is exhausted, the node is pure, or no legal split improves impurity.

A **random forest** trains each tree on a bootstrap sample, which draws $n$ rows with replacement from the original $n$. Each draw misses a given row with probability $1-1/n$, so a tree leaves that row out with probability $(1-1/n)^n\approx e^{-1}$. These *out-of-bag* rows give a check on predictions from trees that did not train on them. If $B$ tree errors at a point have common variance $\sigma^2$ and pairwise correlation $\rho$, then each of the $B(B-1)$ ordered off-diagonal terms contributes covariance $\rho\sigma^2$. The variance of the mean is

```math
\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}
=\rho\sigma^2+\frac{1-\rho}{B}\sigma^2.
```

Averaging many trees reduces the second term. Considering a random subset of features at each node, often around $\sqrt d$ for classification, can reduce the correlation term because the trees are more likely to make different splits.

**Gradient boosting** adds one tree at a time. Write $F_{m-1}(x)$ for the current model prediction and $h_m(x)$ for the new tree. For half squared error, the derivative with respect to the prediction is $F_{m-1}(x)-y$, so the new tree fits the residual $y-F_{m-1}(x)$. For binary log loss, applied to scores, the negative gradient is $y-p$. The model update is $F_m(x)=F_{m-1}(x)+\nu h_m(x)$, where the learning rate $\nu$ controls how much of the correction to apply. Histogram methods group similar feature values into bins, and second-order methods use local loss curvature to choose the leaf correction. Both techniques are developed below.

```python
def gini(counts):
    p = counts / counts.sum(); return 1.0 - np.sum(p * p)

def best_split_fast(X, y, n_classes, feature_ids, min_leaf=1):
    n = len(y); best = (0.0, None, None)
    parent = gini(np.bincount(y, minlength=n_classes).astype(float))
    for j in feature_ids:
        order = np.argsort(X[:, j]); xs, ys = X[order, j], y[order]
        left = np.zeros(n_classes); right = np.bincount(ys, minlength=n_classes).astype(float)
        for i in range(n - 1):
            left[ys[i]] += 1; right[ys[i]] -= 1
            left_size, right_size = i + 1, n - i - 1
            if left_size < min_leaf or right_size < min_leaf or xs[i] == xs[i + 1]:
                continue
            gain = parent - (i + 1) / n * gini(left) - (n - i - 1) / n * gini(right)
            if gain > best[0] + 1e-12: best = (gain, j, (xs[i] + xs[i + 1]) / 2)
    return best

def build_tree(X, y, n_classes, depth=0, max_depth=8, min_leaf=2, max_features=None, r=None):
    counts = np.bincount(y, minlength=n_classes)
    if depth == max_depth or len(y) < 2 * min_leaf or counts.max() == len(y):
        return ("leaf", counts / counts.sum())
    feats = np.arange(X.shape[1]) if max_features is None else r.choice(X.shape[1], max_features, replace=False)
    gain, j, t = best_split_fast(X, y, n_classes, feats, min_leaf=min_leaf)
    if j is None: return ("leaf", counts / counts.sum())
    m = X[:, j] <= t
    return ("node", j, t, build_tree(X[m], y[m], n_classes, depth + 1, max_depth, min_leaf, max_features, r),
            build_tree(X[~m], y[~m], n_classes, depth + 1, max_depth, min_leaf, max_features, r))

def tree_proba(tree, x):
    while tree[0] == "node":
        tree = tree[3] if x[tree[1]] <= tree[2] else tree[4]
    return tree[1]

def random_forest(X, y, n_classes, n_trees=40, max_depth=10, seed=0):
    r = np.random.default_rng(seed); n, d = X.shape; trees = []; oob = np.zeros((n, n_classes))
    for _ in range(n_trees):
        idx = r.integers(0, n, n); out = np.setdiff1d(np.arange(n), idx)
        t = build_tree(X[idx], y[idx], n_classes, max_depth=max_depth, max_features=max(1, int(np.sqrt(d))), r=r)
        trees.append(t)
        for i in out: oob[i] += tree_proba(t, X[i])
    return trees, oob

def forest_predict(trees, X):
    return np.array([np.mean([tree_proba(t, x) for t in trees], axis=0).argmax() for x in X])

from sklearn.datasets import make_classification
Xt, yt = make_classification(n_samples=600, n_features=8, n_informative=5, random_state=1)
Xtr, ytr, Xte, yte = Xt[:400], yt[:400], Xt[400:], yt[400:]
# the split search agrees with exhaustive search on a small node
gain, j, t = best_split_fast(Xtr[:40], ytr[:40], 2, range(8))
def brute(Xs, ys):
    best = 0.0
    for jj in range(Xs.shape[1]):
        for tt in np.unique(Xs[:, jj])[:-1]:
            m = Xs[:, jj] <= tt
            g = gini(np.bincount(ys, minlength=2).astype(float)) - m.mean() * gini(np.bincount(ys[m], minlength=2).astype(float)) - (1 - m.mean()) * gini(np.bincount(ys[~m], minlength=2).astype(float))
            best = max(best, g)
    return best
assert abs(gain - brute(Xtr[:40], ytr[:40])) < 1e-12
split_rows = np.arange(4).reshape(-1, 1)
split_labels = np.array([0, 1, 1, 1])
assert best_split_fast(split_rows, split_labels, 2, [0])[2] == 0.5
assert best_split_fast(split_rows, split_labels, 2, [0], min_leaf=2)[2] == 1.5
single = build_tree(Xtr, ytr, 2, max_depth=10)
acc_tree = np.mean([tree_proba(single, x).argmax() for x in Xte] == yte)
trees, oob = random_forest(Xtr, ytr, 2)
acc_forest = np.mean(forest_predict(trees, Xte) == yte)
has_oob = oob.sum(1) > 0
oob_acc = np.mean(oob[has_oob].argmax(1) == ytr[has_oob])
assert acc_forest > acc_tree and abs(oob_acc - acc_forest) < 0.08
print("tree %.3f, forest %.3f, out-of-bag %.3f" % (acc_tree, acc_forest, oob_acc))

def regression_stump_tree(X, r_, max_depth=3, min_leaf=5):
    # least-squares regression tree used as the weak learner of gradient boosting
    if max_depth == 0 or len(r_) < 2 * min_leaf: return ("leaf", r_.mean())
    best = (0.0, None, None); total = r_.sum(); n = len(r_); base = total ** 2 / n
    for j in range(X.shape[1]):
        o = np.argsort(X[:, j]); xs, rs = X[o, j], r_[o]; cs = np.cumsum(rs)
        for i in range(min_leaf - 1, n - min_leaf):
            if xs[i] == xs[i + 1]: continue
            gain = cs[i] ** 2 / (i + 1) + (total - cs[i]) ** 2 / (n - i - 1) - base   # decrease in squared error
            if gain > best[0]: best = (gain, j, (xs[i] + xs[i + 1]) / 2)
    if best[1] is None: return ("leaf", r_.mean())
    m = X[:, best[1]] <= best[2]
    return ("node", best[1], best[2], regression_stump_tree(X[m], r_[m], max_depth - 1, min_leaf),
            regression_stump_tree(X[~m], r_[~m], max_depth - 1, min_leaf))

def reg_tree_predict(t, X):
    out = np.empty(len(X))
    for i, x in enumerate(X):
        node = t
        while node[0] == "node": node = node[3] if x[node[1]] <= node[2] else node[4]
        out[i] = node[1]
    return out

def gradient_boost(X, y, n_rounds=100, lr=0.1, depth=3):
    F0 = y.mean(); F = np.full(len(y), F0); trees = []
    for _ in range(n_rounds):
        residual = y - F                                  # negative gradient of squared error / 2
        t = regression_stump_tree(X, residual, depth); trees.append(t)
        F += lr * reg_tree_predict(t, X)
    return F0, trees

def gb_predict(F0, trees, X, lr=0.1):
    return F0 + lr * sum(reg_tree_predict(t, X) for t in trees)

Xg = rng.uniform(-3, 3, (500, 2)); yg = np.sin(Xg[:, 0]) * 2 + 0.5 * Xg[:, 1] ** 2 + 0.2 * rng.normal(size=500)
F0, gb = gradient_boost(Xg[:350], yg[:350])
mse_gb = np.mean((gb_predict(F0, gb, Xg[350:]) - yg[350:]) ** 2)
mse_mean = np.mean((yg[:350].mean() - yg[350:]) ** 2)
from sklearn.ensemble import GradientBoostingRegressor
skgb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=5, random_state=0).fit(Xg[:350], yg[:350])
mse_sk = np.mean((skgb.predict(Xg[350:]) - yg[350:]) ** 2)
assert mse_gb < 0.2 * mse_mean and mse_gb < 1.5 * mse_sk
print("gradient boosting test MSE %.3f (scikit-learn %.3f, predicting the mean %.3f)" % (mse_gb, mse_sk, mse_mean))
```

**Follow-ups.** *Why do trees not need feature scaling?* Splits depend only on the order of values within a feature. *How do trees handle missing values?* CART uses surrogate splits; gradient-boosting libraries learn a default direction for missing values at each split. *Why can boosting overfit and bagging rarely does?* Boosting keeps reducing training error by fitting residuals, including noise, so the number of rounds and the learning rate need early stopping on validation data; adding bagged trees only averages away variance. *What is feature importance in a forest, and its pitfall?* Total impurity decrease per feature is biased toward high-cardinality features; permutation importance on held-out data is more reliable but splits credit among correlated features.

## Pruning a tree by cost complexity

A fully grown tree has low bias and high variance; pre-pruning rules (maximum depth, minimum leaf size) are crude, because a split with little gain can enable valuable splits below it. CART instead grows a large tree and prunes it back by *minimal cost-complexity pruning* (Breiman, Friedman, Olshen and Stone, 1984, chapter 3). For a tree $T$ with leaf set $\tilde T$, let $R(T)=\sum_{t\in\tilde T}R(t)$ with $R(t)=p(t)\thinspace i(t)$, the fraction of training samples in the leaf times its impurity (or misclassification rate), and define the penalised risk $R_\alpha(T)=R(T)+\alpha\lvert\tilde T\rvert$.

**The weakest link.** Consider an internal node $t$ with the branch $T_t$ below it. Collapsing the branch into a leaf changes the penalised risk by $R(t)-R(T_t)-\alpha(\lvert\tilde T_t\rvert-1)$, so collapsing pays exactly when

```math
\alpha\ge g(t)=\frac{R(t)-R(T_t)}{\lvert\tilde T_t\rvert-1}.
```

Because impurity is concave, a split never increases the weighted impurity, so $R(t)\ge R(T_t)$ and $g(t)\ge0$. Starting at $\alpha=0$ with the full tree, the first branch to become worth collapsing is the one with the smallest $g$, the weakest link; collapsing it changes $g$ only for its ancestors, which are recomputed, and the process repeats until only the root is left. Breiman et al. proved that for every $\alpha\ge0$ there is a unique smallest subtree $T(\alpha)$ minimising $R_\alpha$, and that weakest-link pruning produces a nested sequence $T_0\supset T_1\supset\dots\supset\lbrace\text{root}\rbrace$ with thresholds $0=\alpha_0< \alpha_1< \dots$ such that $T(\alpha)=T_k$ for $\alpha_k\le\alpha< \alpha_{k+1}$. The whole family of optimal pruned trees is therefore a path of at most one more subtree than the tree has internal nodes, and $\alpha$ is chosen by cross-validation over this path (Breiman et al. evaluate each interval at the geometric mean $\sqrt{\alpha_k\alpha_{k+1}}$).

**Implementation details.** When several nodes attain the minimum $g$ at once, the definition prunes all of them at the same $\alpha$; scikit-learn's `cost_complexity_pruning_path` prunes them one at a time and records the same $\alpha$ twice, which a test must account for. A naive implementation recomputes every $g$ after each prune, $O(m^2)$ for $m$ nodes, which is acceptable for trees of thousands of nodes; updating only the ancestors of the pruned node is the efficient version. The laboratory takes scikit-learn's own unpruned tree (55 leaves) on noisy data, prunes it with the weakest-link rule, and compares the path with scikit-learn's: there are 22 distinct values of $\alpha$, against 23 recorded by scikit-learn because one tie is counted twice, and the values and the risks of the subtrees agree to $4\times10^{-19}$. Both sequences are strictly increasing, as the theorem requires.

```python
# Minimal cost-complexity pruning by weakest links, on scikit-learn's own fitted tree.
from sklearn.tree import DecisionTreeClassifier
def ccp_path(left, right, R):
    """R[t] = node risk (impurity times fraction of samples). Returns alphas and total leaf risk of each subtree."""
    collapsed = np.zeros(len(R), bool)
    def walk(t):                                            # (risk of current leaves under t, number of leaves)
        if left[t] == -1 or collapsed[t]: return R[t], 1
        rl, nl = walk(left[t]); rr, nr = walk(right[t]); return rl + rr, nl + nr
    alphas, risks = [0.0], [walk(0)[0]]
    while not collapsed[0] and left[0] != -1:
        g = {}
        def visit(t):
            if left[t] == -1 or collapsed[t]: return
            rs, nl = walk(t); g[t] = (R[t] - rs) / (nl - 1); visit(left[t]); visit(right[t])
        visit(0)
        a_min = min(g.values())
        for t, v in g.items():
            if v <= a_min + 1e-15: collapsed[t] = True         # prune every weakest link at this alpha
        alphas.append(a_min); risks.append(walk(0)[0])
    return np.array(alphas), np.array(risks)

ccp_X, ccp_y = make_classification(n_samples=400, n_features=6, n_informative=3, flip_y=0.1, random_state=7)
ccp_tree = DecisionTreeClassifier(random_state=0).fit(ccp_X, ccp_y).tree_
ccp_R = ccp_tree.impurity * ccp_tree.weighted_n_node_samples / ccp_tree.weighted_n_node_samples[0]
ccp_a, ccp_risk = ccp_path(ccp_tree.children_left, ccp_tree.children_right, ccp_R)
ccp_ref = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(ccp_X, ccp_y)
# scikit-learn prunes tied weakest links one at a time and records the same alpha twice; merge repeats
ccp_last = np.r_[np.abs(np.diff(ccp_ref.ccp_alphas)) > 1e-12, True]
ccp_ska, ccp_skr = ccp_ref.ccp_alphas[ccp_last], ccp_ref.impurities[ccp_last]
assert len(ccp_a) == len(ccp_ska) and np.allclose(ccp_a, ccp_ska, atol=1e-12) and np.allclose(ccp_risk, ccp_skr, atol=1e-12)
assert np.all(np.diff(ccp_a) > 0) and np.all(np.diff(ccp_risk) > 0)
print("cost-complexity path: %d distinct alphas (%d recorded by scikit-learn, ties counted twice) from a tree with %d leaves; "
      "alphas and risks match to %.1e" % (len(ccp_a), len(ccp_ref.ccp_alphas), ccp_tree.n_leaves, np.abs(ccp_a - ccp_ska).max()))
```

## Second-order histogram boosting

The boosting implementation above is the first-order algorithm for squared error. Classification with the log loss, the default of XGBoost, LightGBM and scikit-learn's histogram booster, needs two more ideas: Newton leaf values and histogram split finding. Chapter 9 derives the first; this section summarises it in the form the code uses and adds the second.

**The second-order objective.** At round $m$, with current scores $F_i$, gradient $g_i=\partial\ell/\partial F_i$ and Hessian $h_i=\partial^2\ell/\partial F_i^2$, the loss of adding a tree $f$ is approximated by $\sum_i\big(g_if(x_i)+\frac12h_if(x_i)^2\big)$ plus the penalty $\gamma\lvert\tilde T\rvert+\frac\lambda2\sum_jw_j^2$ on the leaf values $w_j$. The objective separates over leaves; with $G_j=\sum_{i\in j}g_i$ and $H_j=\sum_{i\in j}h_i$, leaf $j$ contributes $G_jw_j+\frac12(H_j+\lambda)w_j^2$, minimised by $w_j^\ast=-G_j/(H_j+\lambda)$ with value $-\frac12G_j^2/(H_j+\lambda)$. A split of a node into left and right children therefore lowers the objective by

```math
\mathrm{Gain}=\frac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma .
```

For the log loss with $p_i=\sigma(F_i)$, $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$, and the initial score is the log-odds of the base rate. The Hessian is small for confidently classified points, so a leaf can contain many points and almost no curvature, and its Newton value $-G/(H+\lambda)$ can be enormous; this is what `min_child_weight` (a lower bound on $H$ in each child) and $\lambda$ prevent. A further guarantee is available if it is wanted: since $h_i\le\frac14$, replacing every $h_i$ by $\frac14$ makes the quadratic model an upper bound on the log loss (a majorisation), so each round provably decreases the training loss; with the true Hessians and a learning rate $\nu<1$ the decrease is not guaranteed but is what one observes.

**Histograms.** Exact split finding sorts each feature once and sweeps all $n$ thresholds per node. Histogram methods first map each feature to at most $B$ bins at quantile edges, which costs $O(nd\log B)$ once, and then, for each node, accumulate the sums of $g$ and $h$ per bin and feature in $O(n_{\mathrm{node}}d)$ and scan the $B$ bin boundaries in $O(Bd)$. The prefix sums of a histogram give $G_L$ and $H_L$ at every boundary, and $G_R=G-G_L$. The key implementation trick is *histogram subtraction*: sums over disjoint sets add, so the histogram of one child equals the parent's minus its sibling's. Building only the smaller child directly halves the work at each level, and since a row is histogrammed only when it falls into the smaller child, whose size is at most half its parent's, each row is processed at most $1+\log_2n$ times per tree, counting the root. In floating point the subtraction is exact up to rounding of order $10^{-14}$ relative to the sums. Binning also regularises slightly (fewer candidate thresholds), and it is what makes GPU implementations efficient (Ke et al., 2017). Missing values are handled by giving them their own bin and, at each split, computing the gain with that bin sent left and sent right and keeping the better direction, which becomes the default direction at prediction time.

The laboratory implements level-wise trees of depth 3 with 32 quantile bins, $\lambda=1$ and learning rate 0.1, trains 100 rounds on 2,000 examples, and checks the derivation directly. Histogram subtraction agreed with a directly computed histogram to $3.6\times10^{-14}$. On the first tree, the drop of the quadratic objective from the root alone to the fitted tree (535.753943) equalled the sum of the split gains, and the objective computed directly from the tree's predictions equalled $-\frac12\sum_jG_j^2/(H_j+\lambda)$. The training log loss decreased at every round, from 0.6422 to 0.2153. On 1,000 test examples the implementation reached a log loss of 0.2683 and accuracy 0.902, against 0.2680 and 0.902 for scikit-learn's `HistGradientBoostingClassifier` with the same depth, bins, rounds, learning rate and $\lambda$.

```python
# Second-order histogram boosting for log loss.
def make_bins(X, max_bins):
    edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, max_bins + 1)[1:-1])) for j in range(X.shape[1])]
    return edges, lambda Z: np.stack([np.searchsorted(e, Z[:, j], side="right") for j, e in enumerate(edges)], 1)

def grad_hist(Bm, g, h, rows, nb):
    HG = np.stack([np.bincount(Bm[rows, j], weights=g[rows], minlength=nb) for j in range(Bm.shape[1])])
    HH = np.stack([np.bincount(Bm[rows, j], weights=h[rows], minlength=nb) for j in range(Bm.shape[1])])
    return HG, HH

def grow_newton(Bm, g, h, rows, HG, HH, depth, lam, gamma, mcw, nb, stats):
    G, H = HG[0].sum(), HH[0].sum()
    leaf = ("leaf", -G / (H + lam), G, H)
    if depth == 0: return leaf
    GL = np.cumsum(HG, 1)[:, :-1]; HL = np.cumsum(HH, 1)[:, :-1]; GR, HR = G - GL, H - HL
    gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G ** 2 / (H + lam)) - gamma
    gain[(HL < mcw) | (HR < mcw)] = -np.inf
    j, b = np.unravel_index(np.argmax(gain), gain.shape)
    if gain[j, b] <= 0: return leaf
    stats["gains"].append(gain[j, b])
    lmask = Bm[rows, j] <= b; lrows, rrows = rows[lmask], rows[~lmask]
    small, large = (lrows, rrows) if len(lrows) <= len(rrows) else (rrows, lrows)
    sHG, sHH = grad_hist(Bm, g, h, small, nb)                   # build the smaller child's histogram ...
    lHG, lHH = HG - sHG, HH - sHH                              # ... and get the larger one by subtraction
    if not stats["checked"]:
        dHG, dHH = grad_hist(Bm, g, h, large, nb); stats["checked"] = True
        stats["sub_err"] = max(np.abs(lHG - dHG).max(), np.abs(lHH - dHH).max())
    (lh, rh) = ((sHG, sHH), (lHG, lHH)) if small is lrows else ((lHG, lHH), (sHG, sHH))
    return ("node", j, b, grow_newton(Bm, g, h, lrows, *lh, depth - 1, lam, gamma, mcw, nb, stats),
            grow_newton(Bm, g, h, rrows, *rh, depth - 1, lam, gamma, mcw, nb, stats))

def newton_predict(node, Bm):
    out = np.empty(len(Bm))
    for i, b in enumerate(Bm):
        t = node
        while t[0] == "node": t = t[3] if b[t[1]] <= t[2] else t[4]
        out[i] = t[1]
    return out

def leaves(node):
    return [node] if node[0] == "leaf" else leaves(node[3]) + leaves(node[4])

def hist_boost(X, y, rounds=100, lr=0.1, depth=3, lam=1.0, gamma=0.0, mcw=1e-3, max_bins=32):
    edges, binner = make_bins(X, max_bins); Bm = binner(X); nb = max_bins
    F0 = np.log(y.mean() / (1 - y.mean())); F = np.full(len(y), F0); trees, losses = [], []
    rows = np.arange(len(y)); stats = {"gains": [], "checked": False}
    for _ in range(rounds):
        p = sigmoid(F); g, h = p - y, p * (1 - p)                # gradient and Hessian of log loss in F
        HG, HH = grad_hist(Bm, g, h, rows, nb)
        tree = grow_newton(Bm, g, h, rows, HG, HH, depth, lam, gamma, mcw, nb, stats)
        if not trees:                                            # first tree: quadratic model vs gains
            q_obj = sum(-0.5 * G ** 2 / (H + lam) for _, _, G, H in leaves(tree))
            stats["gain_check"] = (-0.5 * g.sum() ** 2 / (h.sum() + lam) - q_obj, sum(stats["gains"]) + gamma * len(stats["gains"]))
            fv = newton_predict(tree, Bm)
            stats["direct_obj"] = np.sum(g * fv + 0.5 * h * fv ** 2) + 0.5 * lam * sum(l[1] ** 2 for l in leaves(tree))
            stats["q_obj"] = q_obj
        trees.append(tree); F += lr * newton_predict(tree, Bm)
        losses.append(np.mean(np.logaddexp(0, F) - y * F))
    return F0, trees, binner, np.array(losses), stats

hb_X, hb_y = make_classification(n_samples=3000, n_features=10, n_informative=6, flip_y=0.05, random_state=11)
hb_Xtr, hb_ytr, hb_Xte, hb_yte = hb_X[:2000], hb_y[:2000].astype(float), hb_X[2000:], hb_y[2000:]
hb_F0, hb_trees, hb_binner, hb_losses, hb_stats = hist_boost(hb_Xtr, hb_ytr)
hb_Fte = hb_F0 + 0.1 * sum(newton_predict(t, hb_binner(hb_Xte)) for t in hb_trees)
hb_ll = np.mean(np.logaddexp(0, hb_Fte) - hb_yte * hb_Fte); hb_acc = np.mean((hb_Fte > 0) == hb_yte)
from sklearn.ensemble import HistGradientBoostingClassifier
hb_sk = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=3, max_leaf_nodes=None, max_bins=32,
                                       l2_regularization=1.0, min_samples_leaf=1, early_stopping=False).fit(hb_Xtr, hb_ytr)
hb_p_sk = np.clip(hb_sk.predict_proba(hb_Xte)[:, 1], 1e-15, 1 - 1e-15)
hb_ll_sk = -np.mean(hb_yte * np.log(hb_p_sk) + (1 - hb_yte) * np.log(1 - hb_p_sk)); hb_acc_sk = hb_sk.score(hb_Xte, hb_yte)
assert hb_stats["sub_err"] < 1e-9
assert abs(hb_stats["gain_check"][0] - hb_stats["gain_check"][1]) < 1e-9 and abs(hb_stats["direct_obj"] - hb_stats["q_obj"]) < 1e-9
assert np.all(np.diff(hb_losses) < 0)
assert hb_ll < 1.05 * hb_ll_sk and abs(hb_acc - hb_acc_sk) < 0.02
print("histogram Newton boosting: subtraction error %.1e; root-to-tree objective drop %.6f = sum of gains %.6f; "
      "train log loss %.4f -> %.4f (monotone); test log loss %.4f, accuracy %.3f; scikit-learn %.4f, %.3f"
      % (hb_stats["sub_err"], *hb_stats["gain_check"], hb_losses[0], hb_losses[-1], hb_ll, hb_acc, hb_ll_sk, hb_acc_sk))
```

## Principal component analysis

Principal component analysis, or PCA, finds directions along which the data vary most. Start by subtracting each feature's sample mean from its column of the data matrix $X$. Choose a unit vector $u$ in feature space. The projections $Xu$ also have mean zero, so their variance is

```math
\frac{1}{n}\lVert Xu\rVert^2=u^\top\Sigma u,\qquad \Sigma=\frac{1}{n}X^\top X.
```

Here $\Sigma$ is the covariance matrix under the convention of dividing by $n$. PCA maximises this variance while keeping $\lVert u\rVert=1$. The constraint matters because doubling the length of $u$ would quadruple the variance without changing the direction.

To see which direction wins, express $u$ in the orthonormal eigenvectors $v_1,\ldots,v_d$ of $\Sigma$. Write $u=\sum_j a_jv_j$ with $\sum_j a_j^2=1$. If $\lambda_j$ is the eigenvalue corresponding to $v_j$, then $u^\top\Sigma u=\sum_j a_j^2\lambda_j$. This is a weighted average of the eigenvalues, so it is at most the largest. Choosing $u=v_1$ for a largest eigenvalue attains the bound. Restricting the next direction to be perpendicular to the first excludes its coordinate and leaves the next largest eigenvalue as the best choice. Tied eigenvalues can give several equally good bases for a subspace.

Using the singular-value decomposition $X=USV^\top$ gives $X^\top X=VS^\top SV^\top$, so the columns of $V$ are the principal directions and each squared singular value divided by $n$ gives its variance. Computing this factorisation directly avoids forming $X^\top X$. To reconstruct a row with $k$ directions, retain its first $k$ projection coefficients and set the rest to zero. Because the directions are orthonormal, the squared reconstruction error is the sum of the discarded squared coefficients. Averaged over rows, this is $\sum_{j>k}\lambda_j$. Choosing the top $k$ directions minimises this error among all linear $k$-dimensional subspaces, equivalently giving the best rank-$`k`$ matrix approximation in squared Frobenius norm. The lab converts the variance for comparison with a library that divides by $n-1$ and verifies the reconstruction formula directly.

```python
def pca(X, k):
    mu = X.mean(0); Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k]; var = S ** 2 / len(X)
    return mu, comps, var[:k], var

Xp = rng.normal(size=(300, 5)) @ rng.normal(size=(5, 5))
mu, comps, var_k, var = pca(Xp, 2)
from sklearn.decomposition import PCA
skp = PCA(2).fit(Xp)
assert np.allclose(np.abs(comps), np.abs(skp.components_), atol=1e-8)      # signs are arbitrary
assert np.allclose(var_k * len(Xp) / (len(Xp) - 1), skp.explained_variance_)
Z = (Xp - mu) @ comps.T; recon = Z @ comps + mu
assert np.isclose(np.sum((Xp - recon) ** 2) / len(Xp), var[2:].sum())    # error = discarded variance
evals = np.linalg.eigvalsh(np.cov(Xp.T, bias=True))[::-1]
assert np.allclose(evals, var)
print("PCA ok: explained variance ratio", np.round(var[:2] / var.sum(), 3))
```

**Follow-ups.** *Should you standardise before PCA?* If features have different units, yes; otherwise the component directions follow the largest-variance unit. *PCA versus an autoencoder?* A linear autoencoder with squared error learns the same subspace (not necessarily the same basis); non-linear autoencoders can capture curved manifolds. *Is PCA good for classification features?* It keeps directions of large variance, which need not be discriminative; linear discriminant analysis uses the labels.

## Gaussian mixtures and expectation–maximisation

A Gaussian mixture describes a population made up of $K$ groups. Component $k$ has probability $\pi_k$, mean $\mu_k$ and covariance $\Sigma_k$. To generate a point, first choose the component and then draw from its Gaussian distribution. Since the component that generated an observed point $x_i$ is unknown, the density of that point is the sum $\sum_k\pi_k \mathcal{N}(x_i\mid\mu_k,\Sigma_k)$. Taking the logarithm of this sum couples all components. Expectation–maximisation, or EM, handles the coupling by alternating between assigning fractional membership and refitting the components.

In the **E-step**, Bayes' rule gives the probability that point $i$ came from component $k$:

```math
r_{ik}=\frac{\pi_k\mathcal{N}(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal{N}(x_i\mid\mu_j,\Sigma_j)}.
```

These probabilities are called *responsibilities*. The numerator is the joint density of the point and the component, and the denominator is the point's total density. Responsibilities sum to one across components for each point.

In the **M-step**, hold the responsibilities fixed. Component $k$ receives a total weight $N_k=\sum_i r_{ik}$. Update $\pi_k=N_k/n$, its share of total weight. Refit the Gaussian using its weighted mean and covariance:

```math
\mu_k=\frac{\sum_i r_{ik}x_i}{N_k},\qquad
\Sigma_k=\frac{\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top}{N_k}.
```

For example, if two scalar observations $0$ and $4$ have responsibilities $3/4$ and $1/4$ for a component, its total weight is one. Its new mean is $(3/4)0+(1/4)4=1$. The variance about that new mean is $(3/4)(0-1)^2+(1/4)(4-1)^2=3$. The variance calculation uses the updated mean.

Here is why exact EM can improve the likelihood. Call the joint density for row $i$ and component $k$ at a candidate parameter set $a_{ik}$. Write the row's log likelihood as $\log\sum_k r_{ik}(a_{ik}/r_{ik})$. Since the logarithm is concave, this is at least $\sum_k r_{ik}\log(a_{ik}/r_{ik})$. With responsibilities computed from the current parameters, $a_{ik}/r_{ik}$ is constant across components at those parameters, so the bound is exact there. Maximising this bound with $r_{ik}$ fixed cannot make the observed log likelihood smaller. This argument assumes an exact E-step and M-step and gives no guarantee of finding a global optimum. Free covariance matrices can also collapse around one point and make the likelihood unbounded. Adding a positive diagonal term to each fitted covariance helps prevent collapse, but changes the update, so the raw-likelihood guarantee does not carry over automatically. The lab checks monotonicity on its particular fixture. If all components instead have equal spherical covariances and positive fixed mixing weights, shrinking their common variance towards zero makes each responsibility concentrate on the nearest centre, as in $k$-means, away from distance ties. [Dempster, Laird and Rubin, Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)

```python
from scipy.stats import multivariate_normal

def gmm_em(X, K, iters=200, seed=0, reg=1e-6):
    r = np.random.default_rng(seed); n, d = X.shape
    mu = X[r.choice(n, K, replace=False)]; cov = np.array([np.cov(X.T) for _ in range(K)]); pi = np.full(K, 1 / K)
    history = []
    for _ in range(iters):
        logp = np.stack([np.log(pi[k]) + multivariate_normal(mu[k], cov[k]).logpdf(X) for k in range(K)], 1)
        ll = np.logaddexp.reduce(logp, axis=1)
        history.append(ll.sum())
        resp = np.exp(logp - ll[:, None])                       # E-step
        Nk = resp.sum(0); pi = Nk / n                            # M-step
        mu = resp.T @ X / Nk[:, None]
        for k in range(K):
            D = X - mu[k]
            cov[k] = (resp[:, k, None] * D).T @ D / Nk[k] + reg * np.eye(d)
    return pi, mu, cov, history

Xm = np.r_[rng.normal([0, 0], 0.5, (200, 2)), rng.normal([4, 4], 0.8, (150, 2)), rng.normal([0, 5], 0.6, (150, 2))]
pi, mu, cov, hist = gmm_em(Xm, 3)
assert all(b >= a - 1e-6 for a, b in zip(hist, hist[1:]))             # monotone log-likelihood
from sklearn.mixture import GaussianMixture
skg = GaussianMixture(3, tol=1e-10, max_iter=1000, random_state=0, n_init=5).fit(Xm)
assert abs(hist[-1] / len(Xm) - skg.score(Xm)) < 1e-3                  # same per-point log-likelihood
truth = np.array([[0, 0], [4, 4], [0, 5]])
assert max(min(np.linalg.norm(m - t) for m in mu) for t in truth) < 0.2
print("GMM ok: log-likelihood per point %.4f (scikit-learn %.4f)" % (hist[-1] / len(Xm), skg.score(Xm)))
```

**Follow-ups.** *How do you choose* $`K`$? By held-out likelihood or by a penalised criterion (BIC), and by whether the components are useful. *Why does EM increase the likelihood?* Because the E-step makes the lower bound tight and the M-step maximises it; the gap is a KL divergence between the posterior and the responsibilities, which is zero after the E-step.

### Numerics and cost of an EM implementation

Two numerical rules make the difference between an EM implementation that works in two dimensions and one that works in two hundred. The first is to compute in the log domain. The Gaussian log-density is $\log\mathcal{N}(x\mid\mu,\Sigma)=-\frac d2\log(2\pi)-\frac12\log\lvert\Sigma\rvert-\frac12(x-\mu)^\top\Sigma^{-1}(x-\mu)$, and for a standard normal point in $d$ dimensions it is about $-\frac d2\log(2\pi e)\approx-1.42d$. Below about $-708$ the exponential of a float64 is subnormal and loses precision, and below about $-745$ it underflows to zero, so a typical standard-normal point around or beyond $d=525$ can have density that rounds to zero. If all component densities round to zero, the responsibilities $`\pi_k\mathcal{N}_k/\sum_j\pi_j\mathcal{N}_j`$ become $0/0$. The log-domain E-step computes $`\log r_{ik}=\log\pi_k+\log\mathcal{N}_k(x_i)-\mathrm{LSE}_j(\log\pi_j+\log\mathcal{N}_j(x_i))`$, and the log-likelihood is the sum of the log-sum-exp terms, which comes for free and is the quantity whose monotonicity the tests assert. The second rule is never to invert $\Sigma$. With the Cholesky factor $\Sigma=LL^\top$, $\log\lvert\Sigma\rvert=2\sum_i\log L_{ii}$ and the Mahalanobis term is $\lVert L^{-1}(x-\mu)\rVert^2$, computed by a triangular solve; both are stable, and the factorisation fails loudly when $\Sigma$ is not positive definite, which is itself a useful diagnostic. Adding $\epsilon I$ to each covariance (scikit-learn's `reg_covar`, $10^{-6}$ by default) keeps it positive definite when a component has fewer points than dimensions, and a component whose total responsibility $N_k$ falls to zero must be re-initialised rather than divided by.

One iteration with full covariances costs $O(nKd^2)$ for the E-step's triangular solves and $O(Kd^3)$ for the factorisations, and stores $O(nK)$ responsibilities; diagonal covariances reduce the first term to $O(nKd)$. The laboratory evaluates two components in $d=800$: the log-densities are about $-1136$, the naive responsibilities are all `nan`, the log-domain responsibilities are valid probabilities, and the Cholesky log-determinant equals `slogdet`.

```python
# Densities underflow in high dimension, log densities do not.
em_r = np.random.default_rng(1485); em_d = 800
em_X = em_r.normal(size=(5, em_d)); em_mu = np.zeros((2, em_d)); em_mu[1] += 0.1
em_logp = np.stack([np.log(0.5) - 0.5 * em_d * np.log(2 * np.pi) - 0.5 * ((em_X - m) ** 2).sum(1) for m in em_mu], 1)
with np.errstate(invalid="ignore"):
    em_naive = np.exp(em_logp) / np.exp(em_logp).sum(1, keepdims=True)
em_log = np.exp(em_logp - np.logaddexp.reduce(em_logp, axis=1, keepdims=True))
assert np.all(np.isnan(em_naive)) and np.allclose(em_log.sum(1), 1)
em_S = np.cov(em_r.normal(size=(2000, 50)).T) + 0.1 * np.eye(50); em_Lc = np.linalg.cholesky(em_S)
assert np.isclose(2 * np.log(np.diag(em_Lc)).sum(), np.linalg.slogdet(em_S)[1])
print("d = %d: log densities about %.0f, so exp() underflows and naive responsibilities are NaN; log-domain rows sum to 1"
      % (em_d, em_logp.mean()))
```

## Linear and quadratic discriminant analysis

Discriminant analysis is the generative counterpart of logistic regression: model each class as a Gaussian, $x\mid y=k\sim\mathcal{N}(\mu_k,\Sigma_k)$, with prior $\pi_k$, and classify by Bayes' rule. The log-posterior is, up to a constant, $\delta_k(x)=-\frac12\log\lvert\Sigma_k\rvert-\frac12(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k)+\log\pi_k$, which is quadratic in $x$ (QDA). If all classes share one covariance $\Sigma$, the quadratic terms cancel between classes and the boundary is linear: $\delta_k(x)=x^\top\Sigma^{-1}\mu_k-\frac12\mu_k^\top\Sigma^{-1}\mu_k+\log\pi_k$ (LDA). For two classes, LDA's posterior has exactly the logistic form $\sigma(w^\top x+b)$, but LDA estimates $w$ from class means and the pooled covariance, which is more efficient when the Gaussian assumption holds and less robust when it fails; logistic regression fits $w$ directly. With $d$ features, QDA estimates $K$ covariance matrices of $d(d+1)/2$ entries each, so it needs much more data.

```python
def lda_fit(X, y):
    classes = np.unique(y); n, d = X.shape
    mus = np.array([X[y == c].mean(0) for c in classes]); priors = np.array([np.mean(y == c) for c in classes])
    Sw = sum((X[y == c] - m).T @ (X[y == c] - m) for c, m in zip(classes, mus)) / (n - len(classes))
    Si = np.linalg.inv(Sw)
    W = mus @ Si; b = -0.5 * np.sum(mus @ Si * mus, 1) + np.log(priors)
    return classes, W, b

def lda_predict(model, X):
    classes, W, b = model; return classes[np.argmax(X @ W.T + b, 1)]

ylab = np.r_[np.zeros(200), np.ones(150), 2 * np.ones(150)]
m = lda_fit(Xm, ylab)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
assert np.mean(lda_predict(m, Xm) == LinearDiscriminantAnalysis().fit(Xm, ylab).predict(Xm)) > 0.995
print("LDA ok")
```

## Density-based clustering: DBSCAN

$k$-means and mixtures need the number of clusters and assume compact clusters. DBSCAN (Ester, Kriegel, Sander and Xu, 1996) instead defines clusters as regions of high density separated by regions of low density, finds their number itself, and labels isolated points as noise. Interviewers ask for it because its definition, and therefore its implementation, is a graph algorithm.

**Definitions.** With a radius $\varepsilon$ and a threshold $m$ ("minPts"), the neighbourhood $N_\varepsilon(x)$ is the set of points within distance $\varepsilon$ of $x$, including $x$ itself. A point is a *core point* if $\lvert N_\varepsilon(x)\rvert\ge m$. A point $q$ is directly density-reachable from a core point $p$ if $q\in N_\varepsilon(p)$; density-reachability is the transitive closure of this relation along chains of core points, and two points are density-connected if both are density-reachable from some point. A cluster is a maximal set of density-connected points. Equivalently, and this is the form to implement: build the graph whose vertices are the core points, with an edge between two core points within $\varepsilon$ of each other; the clusters are its connected components, each extended by the non-core points within $\varepsilon$ of one of its core points (the *border points*); all other points are *noise*. A breadth-first or depth-first search from each unvisited core point, which expands only through core points, computes exactly this.

**What is and is not determined.** The partition of the core points and the set of noise points are unique: they depend only on the graph, not on the order in which points are visited. A border point within $\varepsilon$ of core points of two different clusters belongs to whichever cluster reaches it first, so its label depends on the visiting order; this is the only source of order dependence, and the variant DBSCAN\* avoids it by treating border points as noise. An implementation should therefore be tested against a reference on the core points and on the noise set, not on every label. DBSCAN also needs a single density level: clusters of very different densities cannot all be found with one $\varepsilon$, which motivates OPTICS and HDBSCAN.

**Cost and parameters.** The algorithm performs one range query per point. By brute force this is $O(n^2d)$ time, with $O(n)$ memory if each row of distances is computed and discarded; the laboratory forms the full $n\times n$ distance matrix for clarity, which is acceptable for $n$ in the thousands. A spatial index (a $k$-d tree in low dimension) makes typical queries much faster, but the worst case remains quadratic, for instance when $\varepsilon$ is so large that neighbourhoods contain most of the data (Schubert et al., 2017). The usual heuristic chooses $m$ of at least $d+1$ (often $2d$) and reads $\varepsilon$ off the "knee" of the sorted distances of each point to its $(m-1)$-th nearest neighbour.

The laboratory clusters three Gaussian blobs with 60 uniformly scattered points ($\varepsilon=0.25$, $m=8$). It finds 3 clusters with 513 core points, 38 border points and 59 noise points; the set of core points, their partition into clusters (up to renaming) and the noise set are identical to scikit-learn's. None of the 38 border points is within reach of two clusters here, so the order dependence does not show on this data, but the test is written so that it would not fail if it did.

```python
# DBSCAN by depth-first search over core points, checked against scikit-learn.
def dbscan(X, eps, min_pts):
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)            # exact differences: O(n^2 d) memory, fine for n ~ 1e3
    nbrs = [np.flatnonzero(row <= eps * eps) for row in D2]        # each point is its own neighbour, as in scikit-learn
    core = np.array([len(nb) >= min_pts for nb in nbrs]); labels = -np.ones(len(X), int); c = 0
    for i in range(len(X)):
        if not core[i] or labels[i] != -1: continue
        labels[i] = c; stack = [i]                                  # depth-first expansion over core points
        while stack:
            p = stack.pop()
            for q in nbrs[p]:
                if labels[q] == -1:
                    labels[q] = c
                    if core[q]: stack.append(q)
        c += 1
    return labels, core, nbrs

from sklearn.cluster import DBSCAN
db_r = np.random.default_rng(1484)
db_X = np.r_[db_r.normal([0, 0], 0.3, (200, 2)), db_r.normal([2.5, 0], 0.3, (200, 2)),
             db_r.normal([1.2, 2.2], 0.3, (150, 2)), db_r.uniform(-1.5, 4, (60, 2))]
db_lab, db_core, db_nbrs = dbscan(db_X, 0.25, 8)
db_sk = DBSCAN(eps=0.25, min_samples=8).fit(db_X)
db_core_sk = np.zeros(len(db_X), bool); db_core_sk[db_sk.core_sample_indices_] = True
assert np.array_equal(db_core, db_core_sk)
db_pairs = {(a, b) for a, b in zip(db_lab[db_core], db_sk.labels_[db_core])}
assert len(db_pairs) == len({a for a, _ in db_pairs}) == len({b for _, b in db_pairs})     # same partition of core points
assert np.array_equal(db_lab == -1, db_sk.labels_ == -1)                                    # same noise set
db_border = ~db_core & (db_lab != -1)
db_multi = sum(len({db_lab[q] for q in db_nbrs[i] if db_core[q]}) > 1 for i in np.flatnonzero(db_border))
print("DBSCAN: %d clusters, %d core, %d border (%d reachable from two clusters), %d noise; core partition and noise match scikit-learn"
      % (db_lab.max() + 1, db_core.sum(), db_border.sum(), db_multi, (db_lab == -1).sum()))
```

## Model evaluation from scratch

Interviewers frequently ask for ROC AUC, precision–recall and $k$-fold cross-validation without libraries. The AUC equals the probability that a random positive is scored above a random negative (ties counting one half), which gives an $O(n\log n)$ computation from ranks: $\mathrm{AUC}=\frac{R_+-n_+(n_++1)/2}{n_+n_-}$, where $R_+$ is the sum of the positives' ranks (average ranks for ties). Cross-validation must split before any data-dependent preprocessing (scaling, feature selection, imputation) is fitted, or information from the validation folds leaks into training; for grouped or temporal data the folds must respect groups and time (Chapters 11 and 53).

```python
from scipy.stats import rankdata
def auc_rank(scores, labels):
    r = rankdata(scores); pos = labels == 1; npos, nneg = pos.sum(), (~pos).sum()
    return (r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)

def kfold_indices(n, k, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        yield np.concatenate(folds[:i] + folds[i + 1:]), folds[i]

s = rng.normal(size=300); lab = (rng.random(300) < sigmoid(2 * s)).astype(int); s[:20] = np.round(s[:20])
from sklearn.metrics import roc_auc_score
assert np.isclose(auc_rank(s, lab), roc_auc_score(lab, s))
brute_auc = np.mean([(a > b) + 0.5 * (a == b) for a in s[lab == 1] for b in s[lab == 0]])
assert np.isclose(auc_rank(s, lab), brute_auc)
cv_scores = []
for tr, va in kfold_indices(len(Xc), 5):
    mu_, sd_ = Xc[tr].mean(0), Xc[tr].std(0)                    # fitted on the training fold only
    w = logistic_newton((Xc[tr] - mu_) / sd_, yc[tr], lam=0.01)
    p = sigmoid(add_bias((Xc[va] - mu_) / sd_) @ w)
    cv_scores.append(auc_rank(p, yc[va]))
print("AUC ok; 5-fold CV AUC %.3f +/- %.3f" % (np.mean(cv_scores), np.std(cv_scores)))
```

## Testing classical learners: invariances from the mathematics

Comparing an implementation with a library on one dataset is a good test, but it has a blind spot: it exercises only the inputs that were tried, and a bug that has no effect on those inputs passes. The testing literature calls the difficulty of knowing the correct output the *oracle problem*, and one standard answer is *metamorphic testing* (Chen et al., 2018): find transformations of the input whose effect on the output is known, and check that relation instead of the output itself. For machine-learning algorithms the relations come from the mathematics of the objective, which is why deriving them is part of the implementation round.

**Relations implied by an objective.** A weighted empirical-risk objective $\frac{1}{\sum_iw_i}\sum_iw_i\ell(f(x_i),y_i)+\Omega(f)$ is invariant under any permutation of the triples $(x_i,y_i,w_i)$, so the fitted model must not change when rows are shuffled, up to rounding. It is also unchanged when an example of integer weight $k$ is replaced by $k$ copies of weight one, since both contribute $k\thinspace\ell$ to the numerator and $k$ to the denominator. This second relation catches a bug that a comparison with a library at unit weights cannot: normalising by the number of rows instead of the total weight. With unit weights the two are equal, so the buggy implementation agrees with scikit-learn exactly; with weights it silently changes the effective strength of the penalty. In the laboratory, the correct weighted Newton logistic regression gives the same weights on duplicated data and on weighted data to $10^{-16}$, while the version that divides by the row count differs by 0.10; both pass the permutation test to $10^{-16}$, which shows that the choice of relation matters.

**Relations for other algorithms.** A tree chooses splits by comparing values within one feature, so a strictly increasing transformation of a feature (a logarithm, an exponential, a cube) leaves the partition of the training points unchanged. The thresholds are not invariant, because they are placed midway between consecutive training values and the midpoint of transformed values is not the transformed midpoint, so a new query that falls between two consecutive training values can be routed differently. In the laboratory, after transforming two features by $e^{3x}$ and $x^3$, the predictions on the 300 training points were identical and those on 500 new points were identical for 99.6 percent of them, which is exactly what the theory predicts and a test should encode. PCA computes the covariance of centred data, so translating every point leaves the components unchanged; an implementation that forgets to centre passes a comparison on data that happen to have mean near zero, but fails this test badly (a difference of 0.50 in the components, against $3\times10^{-16}$ for the correct one). Other useful relations are equivariance of $k$-means, mixtures and PCA to a rotation of the data, invariance of $k$-nearest neighbours to a common orthogonal transformation, invariance of standardised linear models to rescaling a feature, and equivariance of every classifier to a renaming of the classes.

**Edge cases and stochastic algorithms.** Each algorithm has inputs on which its formulas break, and a candidate is expected to name them: one class only (logistic regression diverges, AUC is undefined), a constant feature (standardisation divides by zero), duplicate points (the SMO curvature vanishes, DBSCAN counts multiplicities), fewer examples than features (the normal equations are singular, while `lstsq` returns the minimum-norm solution), an empty cluster in $k$-means or a component with zero responsibility in EM, and ties in scores or feature values. Randomised algorithms are tested with a fixed seed and with tolerances derived from the standard error of the estimate (for example, four standard errors), never from an arbitrary constant that a later change of seed will break.

```python
# Invariances derived from the mathematics catch bugs that a single comparison misses.
def weighted_logistic(X, y, wts, lam=0.1, iters=30, buggy=False):
    Xb = add_bias(X); d = Xb.shape[1]; w = np.zeros(d); P = np.eye(d); P[-1, -1] = 0
    norm = len(y) if buggy else wts.sum()                           # bug: divide by the number of rows
    for _ in range(iters):
        p = sigmoid(Xb @ w)
        g = Xb.T @ (wts * (p - y)) / norm + lam * P @ w
        Hs = (Xb * (wts * p * (1 - p))[:, None]).T @ Xb / norm + lam * P
        w -= np.linalg.solve(Hs, g)
    return w
mt_r = np.random.default_rng(1486)
mt_X = mt_r.normal(size=(150, 3)); mt_y = (mt_r.random(150) < sigmoid(mt_X @ [1.0, -1.0, 0.5])).astype(float)
mt_dup = np.r_[np.arange(150), np.arange(50)]                     # rows 0-49 appear twice
mt_wts = np.ones(150); mt_wts[:50] = 2
mt_res = {}
for mt_bug in (False, True):
    w_dup = weighted_logistic(mt_X[mt_dup], mt_y[mt_dup], np.ones(200), buggy=mt_bug)
    w_wt = weighted_logistic(mt_X, mt_y, mt_wts, buggy=mt_bug)
    mt_perm = mt_r.permutation(150)
    w_perm = weighted_logistic(mt_X[mt_perm], mt_y[mt_perm], mt_wts[mt_perm], buggy=mt_bug)
    mt_res[mt_bug] = (np.abs(w_dup - w_wt).max(), np.abs(w_perm - w_wt).max())
assert mt_res[False][0] < 1e-10 and mt_res[False][1] < 1e-10
assert mt_res[True][0] > 1e-3 and mt_res[True][1] < 1e-10            # permutation cannot see this bug; duplication can
# trees: predictions are invariant to a strictly increasing transform of a feature
mt_Xt = mt_r.normal(size=(300, 3)); mt_yt = ((mt_Xt[:, 0] > 0.3) ^ (mt_Xt[:, 1] * mt_Xt[:, 2] > 0.5)).astype(int)
mt_tree_a = build_tree(mt_Xt, mt_yt, 2, max_depth=6)
mt_Xm = mt_Xt.copy(); mt_Xm[:, 0] = np.exp(3 * mt_Xm[:, 0]); mt_Xm[:, 1] = mt_Xm[:, 1] ** 3
mt_tree_b = build_tree(mt_Xm, mt_yt, 2, max_depth=6)
mt_Xq = mt_r.normal(size=(500, 3)); mt_Xqm = mt_Xq.copy(); mt_Xqm[:, 0] = np.exp(3 * mt_Xqm[:, 0]); mt_Xqm[:, 1] **= 3
mt_train = np.mean([np.array_equal(tree_proba(mt_tree_a, a), tree_proba(mt_tree_b, b)) for a, b in zip(mt_Xt, mt_Xm)])
mt_agree = np.mean([np.array_equal(tree_proba(mt_tree_a, a), tree_proba(mt_tree_b, b)) for a, b in zip(mt_Xq, mt_Xqm)])
# PCA: translation invariance of the components; an implementation that forgets to centre fails it
def pca_nocentre(X, k): return np.linalg.svd(X, full_matrices=False)[2][:k]
mt_Xp = mt_r.normal(size=(200, 4)) @ np.diag([3.0, 1.0, 0.5, 0.2])
mt_shift = mt_Xp + np.array([5.0, -3.0, 2.0, 1.0])
mt_ok = np.abs(np.abs(pca(mt_Xp, 2)[1]) - np.abs(pca(mt_shift, 2)[1])).max()
mt_bad = np.abs(np.abs(pca_nocentre(mt_Xp, 2)) - np.abs(pca_nocentre(mt_shift, 2))).max()
assert mt_train == 1.0 and mt_agree > 0.97 and mt_ok < 1e-10 and mt_bad > 0.1
print("metamorphic tests: duplication vs weight %.1e (correct) and %.1e (row-count bug); permutation %.1e and %.1e; "
      "tree after monotone transforms: %.0f%% of training points and %.1f%% of new queries unchanged; PCA shift test %.1e vs %.2f without centring"
      % (mt_res[False][0], mt_res[True][0], mt_res[False][1], mt_res[True][1], 100 * mt_train, 100 * mt_agree, mt_ok, mt_bad))
```

## Cost, memory and vectorisation

The table collects the costs derived in this chapter and in Chapters 7 to 10, for $n$ training points, $d$ features, $K$ classes or clusters, $T$ iterations or trees, and $B$ histogram bins. "Memory" is the working memory beyond the data.

| Algorithm | Training time | Prediction time per point | Working memory |
|---|---|---|---|
| Least squares by QR or SVD | $O(nd^2)$ | $O(d)$ | $O(nd)$ for the factorisation |
| Gradient descent (full batch) | $O(Tnd)$, $T\approx\kappa\log(1/\epsilon)$ | $O(d)$ | $O(d)$ |
| Logistic regression by Newton/IRLS | $O(T(nd^2+d^3))$ | $O(d)$ | $O(d^2)$ |
| Softmax regression by gradient descent | $O(TndK)$ | $O(dK)$ | $O(nK)$ |
| Kernel SVM by SMO | iterations $\times O(nd)$, roughly $O(n^2d)$ to $O(n^3)$ | $O(n_{\mathrm{SV}}d)$ | $O(n^2)$ full kernel, or a column cache |
| CART, exact splits | $O(dn\log n)$ per level | $O(\mathrm{depth})$ | $O(n)$ |
| Histogram boosting | $O(nd\log B)$ once, then $O(nd)$ per level per tree | $O(T\cdot\mathrm{depth})$ | $O(dB)$ per node |
| PCA by thin SVD | $O(nd\min(n,d))$ | $O(dk)$ | $O(nd)$ |
| GMM with full covariances | $O(T(nKd^2+Kd^3))$ | $O(Kd^2)$ | $O(nK+Kd^2)$ |
| $k$-means (Lloyd) | $O(TnKd)$ | $O(Kd)$ | $O(nK)$ or $O(n)$ chunked |
| $k$-NN (brute force) | none | $O(nd)$ | $O(n)$ per query |
| DBSCAN (brute force) | $O(n^2d)$ | not defined | $O(n)$ row by row |

Vectorisation matters because an interpreted loop over samples costs a fixed overhead per iteration that dwarfs the arithmetic, whereas a matrix product runs in optimised, multithreaded BLAS. It has a memory trap, however: broadcasting `Q[:, None, :] - R[None, :, :]` allocates a $\lvert Q\rvert\times\lvert R\rvert\times d$ array before reducing it. The expansion $\lVert q-r\rVert^2=\lVert q\rVert^2-2q^\top r+\lVert r\rVert^2$ replaces it by one matrix product of size $\lvert Q\rvert\times\lvert R\rvert$ (with the clamping at zero discussed in Chapter 60), and processing the queries in chunks bounds the memory independently of the number of queries; for the nearest neighbour itself the term $\lVert q\rVert^2$ is constant per query and can be dropped. In the laboratory, the broadcast form needs 256 MB for 500 queries against 2,000 points in 32 dimensions and would need 1.5 GB for all 3,000 queries, while chunks of 256 queries need 4.1 MB, with identical answers.

```python
# Chunked nearest-neighbour search equals the full computation at bounded memory.
ch_r = np.random.default_rng(1487)
ch_A = ch_r.normal(size=(3000, 32)); ch_B = ch_r.normal(size=(2000, 32))
def nn_full(Q, R):
    return np.argmin(((Q[:, None, :] - R[None, :, :]) ** 2).sum(-1), 1)             # allocates |Q| x |R| x d
def nn_chunked(Q, R, chunk=256):
    rn = (R ** 2).sum(1); out = np.empty(len(Q), int)
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]; out[s:s + chunk] = np.argmin(rn[None] - 2 * q @ R.T, 1)   # |q|^2 is constant per row
    return out
ch_full = nn_full(ch_A[:500], ch_B); ch_chunk = nn_chunked(ch_A, ch_B)
assert np.array_equal(ch_full, ch_chunk[:500])
print("nearest neighbours: broadcast version needs %.0f MB for 500 queries (%.1f GB for all 3000); chunks of 256 need %.1f MB"
      % (500 * 2000 * 32 * 8 / 1e6, 3000 * 2000 * 32 * 8 / 1e9, 256 * 2000 * 8 / 1e6))
```

## Interview questions with model answers

**"Implement $k$-means. What can go wrong?"** Alternate assignment to the nearest centroid and recomputation of centroids; each step does not increase the within-cluster sum of squares, so it converges, but to a local optimum that depends on initialisation (use $k$-means++ and several restarts, Chapter 60); empty clusters must be reseeded; it assumes roughly spherical clusters of similar size and is sensitive to feature scaling and outliers.

**"Your logistic regression's weights are huge and training loss is almost zero. What happened?"** The data are linearly separable (or nearly so, often because a feature leaks the label), so the maximum-likelihood solution is at infinity; add regularisation, and check for leakage.

**"When would you choose naive Bayes?"** For high-dimensional sparse features with little data (text classification), where its strong independence assumption gives a low-variance estimator that trains in one pass; its probabilities are poorly calibrated because correlated features are counted as independent evidence.

**"Why is a random forest's out-of-bag error a fair estimate?"** Each point's prediction uses only trees that did not see it in training, so it is a held-out prediction; it is roughly equivalent to cross-validation with about a third of trees per point.

**"Gradient boosting versus a neural network for tabular data?"** Gradient-boosted trees remain strong defaults on heterogeneous tabular features: they handle mixed scales, missing values and interactions without preprocessing; neural networks help when there are embeddings of high-cardinality categories, sequences, text or images, or very large datasets.

## Hard interview questions with worked answers

**Q1. "Implement an RBF-kernel SVM without libraries. Why can you not update one multiplier at a time, and how do you know you are done?"** Solve the dual, a convex quadratic programme in $\alpha$ with box constraints and the single equality $\sum_iy_i\alpha_i=0$. One multiplier cannot move alone without violating the equality, so SMO moves a pair along $d_i=y_i$, $d_j=-y_j$; the one-dimensional problem has the closed form $t=\mathrm{gain}/(K_{ii}+K_{jj}-2K_{ij})$, clipped to the box. Keep the gradient $G=Q\alpha-\mathbf{1}$ up to date with two kernel columns per step. Choose the pair that most violates the optimality condition, $i=\arg\max_{I_{\mathrm{up}}}(-y_tG_t)$ and $j=\arg\min_{I_{\mathrm{low}}}(-y_tG_t)$, and stop when the violation $m-M$ is below a tolerance; that is exactly the KKT condition. The bias is $\rho=y_tG_t$ for any free multiplier. Follow-ups: identical points give zero curvature (guard it); memory is $O(n^2)$ unless kernel columns are cached; prediction costs $O(n_{\mathrm{SV}}d)$.

**Q2. "Your gradient boosting written from scratch is twenty times slower than LightGBM on ten million rows. Where does the time go?"** Probably in split finding. Sorting (or sweeping all thresholds of) every feature at every node costs $O(n_{\mathrm{node}}d\log n)$; binning once into $B\le256$ quantile bins replaces it by one pass that accumulates gradient and Hessian sums per bin, $O(n_{\mathrm{node}}d)$, and a scan over $B$ bins. Histogram subtraction computes the larger child's histogram from the parent and the smaller child, so each row is touched at most $\log_2n$ times per tree. Further gains come from leaf-wise growth, gradient-based sampling of rows, bundling of sparse features and parallelism over features or row blocks within one tree, since trees themselves are sequential (Chapter 9).

**Q3. "Your weighted logistic regression matches scikit-learn when all weights are one but not otherwise. What is the bug and how would a test have found it?"** The likely bug is normalising the weighted loss by the number of rows instead of the sum of the weights, which changes the effective penalty only when the weights are not all one. A metamorphic test finds it without any library: an example with integer weight $k$ must be equivalent to $k$ copies of weight one, a property of the objective itself.

**Q4. "Gradient descent on your least-squares problem converges with a learning rate of 0.01 and explodes at 0.02. Explain, and fix it without guessing."** The error evolves as $e_{t+1}=(I-\eta H)e_t$, so the iteration converges if and only if $\eta<2/\lambda_{\max}(H)$; here $\lambda_{\max}$ lies between 100 and 200. Estimate $\lambda_{\max}$ by a few steps of power iteration on $H$ (each costs two matrix–vector products with $X$) and use $\eta=1/\lambda_{\max}$, or better, standardise the features, which reduces both $\lambda_{\max}$ and the condition number and so the number of iterations, $\kappa\log(1/\epsilon)$.

**Q5. "Your DBSCAN agrees with scikit-learn except for a handful of points. Is it wrong?"** Not necessarily. Core points, their partition into clusters and the noise set are uniquely determined by $\varepsilon$ and the minimum count, so they must agree (after renaming clusters); a border point within reach of two clusters is assigned by visiting order, so those labels may legitimately differ. Check whether the disagreeing points are such border points, and check the neighbourhood convention: scikit-learn counts the point itself and uses $\le\varepsilon$.

**Q6. "You fit a Gaussian mixture to 500-dimensional embeddings and get NaN after the first E-step."** In a few hundred dimensions the log-densities fall to $-700$ and below, where the exponential first loses precision (subnormal numbers) and then underflows to zero, so the responsibilities become $0/0$. Work in the log domain with log-sum-exp; compute log-densities from a Cholesky factor rather than an inverse; add a small multiple of the identity to every covariance, because a component with fewer than $d$ points has a singular covariance; consider diagonal or tied covariances, since a full covariance has $d(d+1)/2=125{,}250$ parameters per component.

**Q7. "How would you choose how much to prune a tree?"** Compute the cost-complexity path: the thresholds $\alpha_k$ at which weakest links are collapsed, which give a nested sequence of subtrees, each optimal for an interval of $\alpha$. Estimate the error of each subtree by cross-validation (evaluating each interval at $\sqrt{\alpha_k\alpha_{k+1}}$), and pick the smallest error or, with Breiman's one-standard-error rule, the simplest subtree within one standard error of it.

## Exercises

**Exercise 148.1.** Show that the gradient of the logistic loss is $\frac1nX^\top(p-y)$.

*Solution.* For one example, $\ell=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$ with $z=x^\top w$. Since $\frac{d}{dz}\log\sigma(z)=1-\sigma(z)$ and $\frac{d}{dz}\log(1-\sigma(z))=-\sigma(z)$, $\frac{d\ell}{dz}=-y(1-\sigma)+(1-y)\sigma=\sigma-y$, and $\frac{\partial z}{\partial w}=x$. Averaging gives the result.

**Exercise 148.2.** In the random-forest variance formula, what happens as $B\to\infty$ with $\rho=0.3$? What reduces the limit?

*Solution.* The variance tends to $\rho\sigma^2=0.3\sigma^2$; more trees cannot remove it. Reducing the correlation between trees (fewer features per split, more randomisation) lowers the limit, at the cost of higher variance of each tree.

**Exercise 148.3.** Why does PCA via `np.linalg.eigh(X.T @ X)` lose accuracy compared with the SVD of $X$, and when does it matter?

*Solution.* Forming $X^\top X$ squares the singular values, so components with small singular values relative to the largest lose precision (their eigenvalues fall near the floating-point noise of the largest); it matters when the spectrum spans many orders of magnitude or in single precision.

**Exercise 148.4.** Modify `gradient_boost` for binary classification with log loss.

*Solution.* Initialise $F_0=\log(\bar y/(1-\bar y))$; at each round compute $p=\sigma(F)$ and fit the tree to the negative gradient $y-p$; optionally replace each leaf value by the Newton step $\sum(y-p)/\sum p(1-p)$ over the leaf's points; predict $\sigma(F)$.

**Exercise 148.5.** The EM log-likelihood in the laboratory increases monotonically. Construct a situation in which it diverges to infinity, and explain the role of `reg`.

*Solution.* If a component's mean coincides with one data point and its covariance shrinks toward zero, that point's density grows without bound while other points are explained by other components, so the likelihood is unbounded. Adding $\epsilon I$ to every covariance bounds the density and the likelihood.

**Exercise 148.6.** For gradient descent on a strongly convex quadratic with eigenvalues in $[\mu,L]$, show that $\eta^\ast=2/(L+\mu)$ minimises the contraction factor and that the resulting factor is $(\kappa-1)/(\kappa+1)$.

*Solution.* $\rho(\eta)=\max(\lvert1-\eta\mu\rvert,\lvert1-\eta L\rvert)$. The first term decreases in $\eta$ while $\eta<1/\mu$, the second increases once $\eta>1/L$; the maximum of a decreasing and an increasing function is minimised where they are equal, $1-\eta\mu=\eta L-1$, giving $\eta^\ast=2/(L+\mu)$ and $\rho=1-2\mu/(L+\mu)=(L-\mu)/(L+\mu)=(\kappa-1)/(\kappa+1)$.

**Exercise 148.7.** Derive the unclipped SMO step for the pair $(i,j)$ and show that it keeps $y^\top\alpha$ unchanged.

*Solution.* Along $d$ with $d_i=y_i$, $d_j=-y_j$, $y^\top d=y_i^2-y_j^2=0$, so the equality constraint is preserved. $f(\alpha+td)=f(\alpha)+t\thinspace G^\top d+\frac{t^2}2d^\top Qd$ with $G^\top d=y_iG_i-y_jG_j$ and $d^\top Qd=K_{ii}+K_{jj}-2K_{ij}$. Setting the derivative to zero gives $t=(y_jG_j-y_iG_i)/(K_{ii}+K_{jj}-2K_{ij})=\big((-y_iG_i)-(-y_jG_j)\big)/(K_{ii}+K_{jj}-2K_{ij})$.

**Exercise 148.8.** Show that the $\ell_2$-penalised softmax regression optimum satisfies $W\mathbf{1}=0$ when every column is penalised, and explain what changes if one column is fixed at zero instead.

*Solution.* Let $c=\frac1KW\mathbf{1}$ and $W'=W-c\mathbf{1}^\top$. The logits of each example change by the same amount $x^\top c$, so the loss is unchanged, while $\lVert W'\rVert^2=\lVert W\rVert^2-K\lVert c\rVert^2$, smaller unless $c=0$. Hence an optimum has $c=0$. Fixing one column at zero is another way of removing the redundancy; the probabilities at the unpenalised optimum are the same, but with a penalty the two parameterisations are different models, because penalising $K-1$ columns relative to a reference class is not symmetric in the classes.

**Exercise 148.9.** Prove that in cost-complexity pruning $g(t)\ge0$ when $R$ is the weighted Gini impurity.

*Solution.* Gini impurity $i(p)=1-\sum_kp_k^2$ is concave in the class proportions $p$. A node's proportions are the weighted average of its children's, $p=\frac{n_L}np_L+\frac{n_R}np_R$, so $i(p)\ge\frac{n_L}ni(p_L)+\frac{n_R}ni(p_R)$ by Jensen's inequality; multiplying by $p(t)$ gives $R(t)\ge R(t_L)+R(t_R)$, and by induction $R(t)\ge R(T_t)$ for every branch. The denominator $\lvert\tilde T_t\rvert-1$ is positive for an internal node.

**Exercise 148.10.** In histogram boosting, explain why each row is used to build at most $1+\log_2n$ histograms per tree when the smaller child is always built directly and the larger by subtraction.

*Solution.* A row is processed only in the root and whenever it lands in the smaller child of a split. The smaller child has at most half the rows of its parent, so each time the row is processed the size of the node containing it has at least halved since the previous time. Starting from $n$, this can happen at most $\log_2n$ times after the root. With depth-limited trees the bound is $\min(\mathrm{depth},\log_2n)+1$ including the root.

## Fundamentals and follow-up

### Implementing classifier gradients

**Fundamentals.** A logistic model predicts probability $p=0.8$ for a positive label $y=1$. The derivative of binary log loss with respect to the logit is $p-y$. Find that derivative.

**Follow-up.** Derive $p-y$ from the stable symbolic loss $L(z)=\log(1+e^z)-yz$ for a real logit $z$ and label $y\in\lbrace0,1\rbrace$.

### Worked solutions

**Fundamentals.** It is $0.8-1=-0.2$. A small increase in the logit reduces the loss locally.

**Follow-up.** Differentiate the first term to obtain $e^z/(1+e^z)=1/(1+e^{-z})$, the probability $p$. Differentiating $yz$ with respect to $z$ gives $y$ because the label is fixed. Their difference is $p-y$. For numerical evaluation, implement the logarithmic term using an overflow-resistant softplus.

## Further reading

Trevor Hastie, Robert Tibshirani and Jerome Friedman, *The Elements of Statistical Learning* (2nd edition, 2009), derives every method of this chapter; Christopher Bishop, *Pattern Recognition and Machine Learning* (2006), chapter 9, treats mixtures and EM. Shai Shalev-Shwartz et al., "Pegasos: primal estimated sub-gradient solver for SVM" (ICML 2007); Leo Breiman, "Random forests" (Machine Learning, 2001); Jerome Friedman, "Greedy function approximation: a gradient boosting machine" (Annals of Statistics, 2001). Chapters 7 to 11 contain the theory and Chapter 60 the remaining from-scratch implementations.

For the material added in this edition: John Platt, "Sequential minimal optimization: a fast algorithm for training support vector machines" (Microsoft Research technical report, 1998); S. Sathiya Keerthi et al., "Improvements to Platt's SMO algorithm for SVM classifier design" (*Neural Computation*, 2001), and Keerthi and Elmer Gilbert, "Convergence of a generalized SMO algorithm for SVM classifier design" (*Machine Learning*, 2002); Rong-En Fan, Pai-Hsuen Chen and Chih-Jen Lin, "Working set selection using second order information for training support vector machines" (*JMLR*, 2005); Chih-Chung Chang and Chih-Jen Lin, "LIBSVM: a library for support vector machines" (*ACM TIST*, 2011); Leo Breiman, Jerome Friedman, Richard Olshen and Charles Stone, *Classification and Regression Trees* (1984), chapter 3, for minimal cost-complexity pruning; Tianqi Chen and Carlos Guestrin, "XGBoost" (KDD 2016), and Guolin Ke et al., "LightGBM" (NeurIPS 2017), for second-order and histogram boosting; Dankmar Böhning, "Multinomial logistic regression algorithm" (*Annals of the Institute of Statistical Mathematics*, 1992), for the Hessian bound; Martin Ester, Hans-Peter Kriegel, Jörg Sander and Xiaowei Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise" (KDD 1996), and Erich Schubert et al., "DBSCAN revisited, revisited" (*ACM Transactions on Database Systems*, 2017); Tsong Yueh Chen et al., "Metamorphic testing: a review of challenges and opportunities" (*ACM Computing Surveys*, 2018).
