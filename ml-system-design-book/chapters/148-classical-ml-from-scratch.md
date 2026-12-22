# Classical machine learning from scratch

In many machine learning interviews you get an empty file, NumPy and about 45 minutes. The task sounds simple: "Implement logistic regression" or "Write a decision tree". The code is often only 20 lines. The rest of the time is for questions. Why is this the gradient? What happens if the classes can be separated perfectly? How do you know that the program is right?

This chapter prepares you for both parts. Each method is presented in the same order. First comes a tiny example that you can calculate by hand. Then comes the formula, with every step. Then come the program and a check against an independent source. At the end come the questions that an interviewer asks next.

A few classical methods are implemented in other chapters: $k$-means in Chapters 10 and 60, $k$-nearest neighbours and naive Bayes in Chapters 8 and 60. Chapters 7 to 11 explain when to use which method. Here the main subject is how to build them.

## Before you write code

### The symbols

We have $n$ examples and $d$ features. Example $i$ has a column of numbers $x_i$, its features, and a target $y_i$. The table $X$ has one row for each example. So the row number $i$ of $X$ is $x_i$ written horizontally, which is $x_i^\top$. The sign $^\top$ means "transposed": rows become columns.

The model has a vector of weights $w$. The product $x_i^\top w$ multiplies each feature by its weight and adds the results. For $x_i=(2,3)$ and $w=(10,1)$ it is $2\times10+3\times1=23$. The product $Xw$ does this for all rows at once and gives a vector with $n$ numbers.

Most models also need a constant that is added to every prediction, the **intercept** or **bias**. There is a trick to avoid a special case. Add a column to $X$ that contains only ones. Its weight is then the constant. In this chapter it is always the last column, and the function `add_bias` adds it.

The length of a vector is $\lVert w\rVert=\sqrt{w_1^2+w_2^2+\cdots}$. The **gradient** $\nabla L(w)$ is the list of all partial derivatives of $L$: entry $j$ says how fast $L$ grows when only $w_j$ grows. All programs use float64 numbers, which keep about 16 decimal digits.

### A plan for the 45 minutes

Begin by asking for what is missing. What are the shapes of the inputs? Are the labels $0$ and $1$ or $-1$ and $+1$? Is there a penalty, and does it include the intercept? Can values be missing? Then write the formula of the loss on the board, before any code. Most wrong programs implement a formula that nobody has written down.

Then write the simplest correct version and test it on two or three rows with a known answer. Only after that make it fast. While you write, say the shape of every array aloud. An error in a shape is the most frequent error, and NumPy often hides it. For example, a vector of shape `(n,)` minus a column of shape `(n, 1)` is not an error. It gives an `n` by `n` table.

Four kinds of checks are used again and again in this chapter. The first is a tiny example calculated by hand. The second is a **gradient check**, which compares the derivative in the program with $(L(w+\varepsilon)-L(w-\varepsilon))/(2\varepsilon)$ for one weight at a time. The third is a comparison with another method or a library. The fourth is a property that must always hold, for example that the loss falls or that the order of the rows does not matter.

The blocks of this chapter build on each other. If you want to repeat them, run them in order. The first one fixes the random numbers.

```python
import numpy as np
rng = np.random.default_rng(148)
```

## Linear regression in three ways

### A small example first

There are three examples with one feature: $x=0,1,2$ with the targets $y=1,3,4$. We look for a line $ax+b$ that comes close to all three. With the column of ones, the table and the targets are

```math
X=\begin{pmatrix}0&1\\ 1&1\\ 2&1\end{pmatrix},\qquad
y=\begin{pmatrix}1\\ 3\\ 4\end{pmatrix},\qquad
w=\begin{pmatrix}a\\ b\end{pmatrix}.
```

The **residual** of an example is the prediction minus the target, $r_i=x_i^\top w-y_i$. Large residuals are bad in both directions, so we square them. The loss is the mean of the squares, with an additional factor $1/2$:

```math
L(w)=\frac1{2n}\sum_{i=1}^{n}r_i^2 .
```

The factor $1/2$ does not change which $w$ is best. It only cancels the $2$ that appears in the derivative.

### The gradient

Change only the weight $w_j$. The residual $r_i$ contains the term $x_{ij}w_j$, so its derivative is $x_{ij}$. The derivative of $r_i^2$ is therefore $2r_ix_{ij}$, by the chain rule. Summing over the examples and multiplying by $1/(2n)$ gives

```math
\frac{\partial L}{\partial w_j}=\frac1n\sum_{i=1}^{n}r_ix_{ij}.
```

The sum multiplies column $j$ of $X$ with the residuals. Doing this for all columns at once is the product $X^\top r$. So the whole gradient is

```math
\nabla L(w)=\frac1nX^\top(Xw-y).
```

In the example we start at $a=b=0$. All predictions are $0$, so the residuals are $-1,-3,-4$. The derivative for $a$ is $(0\times(-1)+1\times(-3)+2\times(-4))/3=-11/3=-3.67$. For $b$ it is $(-1-3-4)/3=-2.67$. Both are negative, so both weights should grow. With a step of $0.1$ times the gradient we reach $a=0.367$ and $b=0.267$. The loss falls from $26/6=4.33$ to $2.52$.

### Way 1: solve the equations

At the lowest point, all derivatives are zero. So $X^\top(Xw-y)=0$, which is

```math
X^\top Xw=X^\top y .
```

These are the **normal equations**. In the example, $`X^\top X=\begin{pmatrix}5&3\cr 3&3\end{pmatrix}`$ and $X^\top y=(11,8)$. The two equations are $5a+3b=11$ and $3a+3b=8$. Subtract them: $2a=3$, so $a=1.5$. Then $b=(8-4.5)/3=1.167$.

Check it. The predictions are $1.167$, $2.667$ and $4.167$. The residuals are $0.167$, $-0.333$ and $0.167$. Their sum is zero, and so is their product with $x$: $-0.333+2\times0.167=0$. This is what the normal equations say: the residual has product zero with every column of $X$. No column contains information that could still make the error smaller.

### Way 2: a decomposition

The normal equations have a weakness when two columns are almost equal. The **condition number** of $X$ measures this. It is the largest singular value of $X$ divided by the smallest (Chapter 1). As a rule of thumb, if it is $10^5$, about 5 of the 16 digits are lost. The eigenvalues of $X^\top X$ are the squares of the singular values of $X$. So its condition number is the square, here $10^{10}$, and about 10 digits are lost.

A QR or a singular value decomposition works directly with $X$ and avoids the square. This is what `np.linalg.lstsq` does. For $n$ rows and $d$ columns with $n>d$, it needs a number of operations proportional to $nd^2$. There is a second advantage. If columns depend on each other, many vectors $w$ are equally good. `lstsq` then returns the shortest one.

### Way 3: gradient descent

Start anywhere and repeat $w\leftarrow w-\eta\nabla L(w)$. The number $\eta$ is the **learning rate** or step size. One step needs the products $Xw$ and $X^\top r$, so only about $nd$ operations. This is the way to go when $X$ is too large for a decomposition, or when the products are cheap because $X$ is mostly zeros. The next section shows how to choose $\eta$.

### Ridge regression: a penalty for large weights

**Ridge** regression adds $\frac\lambda2\sum_jw_j^2$ to the loss, where the sum leaves out the intercept. Why leave it out? If all targets grow by 100, the predictions should grow by 100 and nothing else should change. A penalty on the intercept would prevent this.

The derivative of the penalty is $\lambda w_j$ for each feature weight and zero for the intercept. Let $P$ be the table with ones on the diagonal, except for a zero at the intercept. Then the derivative is $\lambda Pw$. Set the complete gradient to zero and multiply by $n$:

```math
(X^\top X+n\lambda P)\thinspace w=X^\top y .
```

In the example, take $\lambda=1/3$, so $n\lambda=1$. Only the first equation changes: $6a+3b=11$ and $3a+3b=8$. So $a=1$ and $b=5/3$. The slope has shrunk from $1.5$ to $1$.

For $\lambda>0$ there is always exactly one solution, even if columns repeat. To see it, take any change $v$ of the weights that is not zero. The matrix gives $v^\top(X^\top X+n\lambda P)v=\lVert Xv\rVert^2+n\lambda\sum_jv_j^2$, again without the intercept in the sum. If a feature weight changes, the second part is positive. If only the intercept changes, all predictions change by the same amount, and the first part is positive. So the result is never zero, and the matrix can be inverted.

There is a trap in comparisons. The library scikit-learn uses the *sum* of the squares for `Ridge` and not the mean. Its parameter `alpha` is therefore our $n\lambda$. Many "wrong" programs only use another definition of the penalty.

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

The program checks each way against another one: gradient descent against `lstsq`, and ridge against gradient descent and scikit-learn.

### What an interviewer asks next

"Why did you standardise the features?" Suppose that one feature is a house's area in square metres and another its number of rooms. The loss is then very steep in one direction and flat in the other. A step that is safe for the steep direction is tiny for the flat one. After standardising, each feature has mean zero and standard deviation one, and the directions are more similar.

"There are $10^5$ features. Can you use the normal equations?" The matrix $X^\top X$ has $10^{10}$ entries of 8 bytes, which is 80 GB. Solving takes about $d^3=10^{15}$ operations. Use gradient steps on small batches, or the conjugate gradient method, which needs only products with $X$.

"When are the usual standard errors of the weights right?" The errors of the examples must be independent and have the same variance, and the linear model must be right. For exact statements with few examples they must also be normally distributed. If the variance changes from example to example, use robust standard errors (Chapter 4).

## Why gradient descent converges or explodes

"I changed the learning rate from 0.01 to 0.02 and the loss became infinite. Why so suddenly?" For linear regression there is an exact answer, and it needs only a few lines.

### One weight

Take the loss $L(w)=\frac h2w^2$ with one weight. It is a parabola with its lowest point at zero, and $h$ says how steep it is. The derivative is $hw$. One step gives

```math
w\leftarrow w-\eta hw=(1-\eta h)\thinspace w .
```

Each step multiplies the distance to the best point by the same number $1-\eta h$. If this number lies between $-1$ and $1$, the distance goes to zero. If it is below $-1$, each step jumps over the lowest point and lands further away than before. The limit is $1-\eta h=-1$, so $\eta=2/h$.

### Many weights

Let $`w^*`$ be the best weights and $`e_t=w_t-w^*`$ the error after $t$ steps. Write $H=X^\top X/n$. The normal equations say $`X^\top y=X^\top Xw^*`$. Put this into the gradient:

```math
\nabla L(w_t)=\frac1nX^\top(Xw_t-y)=\frac1nX^\top X(w_t-w^*)=He_t .
```

One step is $w_{t+1}=w_t-\eta He_t$. Subtract $`w^*`$ on both sides:

```math
e_{t+1}=(I-\eta H)\thinspace e_t,\qquad\text{so}\qquad e_t=(I-\eta H)^te_0 .
```

This is the case with one weight again, once for each eigenvector of $H$. An eigenvector is a direction that $H$ only stretches, by its eigenvalue $\lambda_i$. In this direction, each step multiplies the error by $1-\eta\lambda_i$.

Take an example with two eigenvalues, $1$ and $10$. With $\eta=0.1$, the factors are $0.9$ and $0$. The steep direction is finished after one step. The flat one still has $0.9^{10}=35$ percent of its error after 10 steps. With $\eta=0.21$, the factors are $0.79$ and $-1.1$. The flat direction becomes better, but the steep one grows. After 50 steps it is $1.1^{50}=117$ times as large as at the start. This is the explosion. It comes suddenly because the size of the factor passes $1$ at one exact value of $\eta$.

### The best step size

Let $\mu$ be the smallest and $\Lambda$ the largest eigenvalue of $H$, and assume first that $\mu>0$. The slowest direction decides. So the error shrinks per step, in the long run, by the factor

```math
\rho(\eta)=\max\big(\lvert1-\eta\mu\rvert,\ \lvert1-\eta\Lambda\rvert\big).
```

Gradient descent converges from every start if and only if $0<\eta$ and $\eta< 2/\Lambda$. The ratio $\kappa=\Lambda/\mu$ is the condition number of $H$. Two choices are important.

The safe choice is $\eta=1/\Lambda$. The factor is $1-\mu/\Lambda=1-1/\kappa$. How many steps make the error $\epsilon$ times as large? We need $(1-1/\kappa)^t=\epsilon$. For large $\kappa$, $\ln(1-1/\kappa)$ is about $-1/\kappa$. So $t$ is about $\kappa\ln(1/\epsilon)$. With $\kappa=222$ and $\epsilon=0.01$, this is $222\times4.61$, about 1,020 steps.

The fastest choice makes both sizes equal: $1-\eta\mu=\eta\Lambda-1$. This gives $\eta=2/(\Lambda+\mu)$ and the factor $(\kappa-1)/(\kappa+1)$. In the small example $\eta=2/11=0.182$, and the factor is $9/11=0.82$ instead of $0.9$. For large $\kappa$, this needs about half as many steps. But it is already close to the limit $2/\Lambda$, so a small error in $\Lambda$ is dangerous.

### What follows from this

Standardising the features helps when their units are the reason for a large $\kappa$. It cannot help when columns depend on each other.

The slow directions have small eigenvalues. In these directions the data vary little. If we start at zero and stop early, the weights in these directions are still almost zero. Ridge regression also makes exactly these directions small. So stopping early acts similarly to a ridge penalty (Chapter 7).

If columns depend on each other, some eigenvalues are zero. The factor in these directions is $1$, so nothing ever changes there. The other directions converge as before. Starting from zero, gradient descent therefore ends at the shortest of all best solutions, the same one that `lstsq` returns.

All this is for full gradients. With small random batches and a constant step, the error does not go to zero. It stops at a noise level that is, for small steps, roughly proportional to $\eta$. Therefore the step size is reduced during training, or the last weights are averaged (Chapter 5).

The laboratory builds a problem with $\kappa=222.1$ and makes 400 steps. It measures the factor over the last 100 of them.

| Step size | Predicted factor | Measured factor | Error after 400 steps |
|---|---|---|---|
| $1/\Lambda$ | 0.99550 | 0.99550 | 0.50 |
| $2/(\Lambda+\mu)$ | 0.99104 | 0.99104 | 0.0995 |
| $2.05/\Lambda$ | 1.05000 | 1.05000 | $6\times10^8$ |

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

In practice you do not need all eigenvalues. A few rounds of **power iteration** estimate the largest one: start with a random vector $v$, repeat $v\leftarrow Hv$, and divide it by its length each time. The length before the division approaches $\Lambda$. Each round needs one product with $X$ and one with $X^\top$.

## Logistic regression

### From a score to a probability

Now the target is $0$ or $1$, for example "no fraud" or "fraud". The model first computes a score $z=x^\top w$, which can be any number. The **sigmoid** function turns it into a probability:

```math
\sigma(z)=\frac1{1+e^{-z}} .
```

A score of $0$ gives $0.5$. A score of $2$ gives $0.88$, and $-2$ gives $0.12$. The two sides always add up to one: $\sigma(-z)=1-\sigma(z)$. The score is also called the **logit**.

The loss is the negative logarithm of the probability that the model gave to the true label. With $p_i=\sigma(z_i)$, this is $-\ln p_i$ if $y_i=1$ and $-\ln(1-p_i)$ if $y_i=0$. One formula covers both cases:

```math
L(w)=-\frac1n\sum_{i=1}^{n}\big[y_i\ln p_i+(1-y_i)\ln(1-p_i)\big].
```

Suppose the true label is $1$. A model that says $0.9$ pays $-\ln0.9=0.105$. One that says $0.01$ pays $4.6$. Being wrong with confidence is expensive.

### The gradient, step by step

First we need the derivative of $\sigma$. Write it as $(1+e^{-z})^{-1}$. The chain rule gives $e^{-z}/(1+e^{-z})^2$. This is the product of $1/(1+e^{-z})$, which is $\sigma$, and $e^{-z}/(1+e^{-z})$, which is $1-\sigma$. So $\sigma'(z)=\sigma(z)(1-\sigma(z))$.

Now take one example. The derivative of $\ln p$ with respect to $z$ is $p(1-p)/p=1-p$. The derivative of $\ln(1-p)$ is $-p(1-p)/(1-p)=-p$. The derivative of the loss is therefore

```math
\frac{\partial\ell}{\partial z}=-y(1-p)+(1-y)p=-y+yp+p-yp=p-y .
```

It is again "prediction minus target". The score $z=x^\top w$ changes by $x_j$ when $w_j$ changes by one. The average over the examples is

```math
\nabla L(w)=\frac1nX^\top(p-y).
```

This is the formula of linear regression with $p$ in the place of $Xw$. But $p$ is not linear in $w$. So we cannot solve "gradient equals zero" directly and need an iterative method.

### Newton's method

Gradient descent knows the slope but not the curvature. **Newton's method** uses both. Near the current weights it replaces the loss by the parabola with the same slope and curvature, and it jumps to the lowest point of this parabola.

The curvature is the table of second derivatives, the **Hessian** $H$. The derivative of $p_i-y_i$ with respect to $z_i$ is $p_i(1-p_i)$. So example $i$ contributes $p_i(1-p_i)x_ix_i^\top$, and

```math
H=\frac1nX^\top SX,\qquad S\text{ diagonal with }S_{ii}=p_i(1-p_i).
```

After a change $-\Delta$ of the weights, the parabola has the value $L-\nabla L^\top\Delta+\frac12\Delta^\top H\Delta$. Its derivative with respect to $\Delta$ is $-\nabla L+H\Delta$. Setting it to zero gives the linear system $H\Delta=\nabla L$. We solve it and replace $w$ by $w-\Delta$.

Here is a complete example with one weight. Three examples have $x=1$ and the labels $1,1,0$. The best probability is $2/3$, so the best weight is $`w^*=\ln2=0.6931`$, because $\sigma(\ln2)=1/(1+\frac12)$. Start at $w=0$, where $p=0.5$. The gradient is $0.5-2/3=-0.1667$ and the curvature $0.5\times0.5=0.25$. Newton's step gives $w=0+0.1667/0.25=0.6667$. Now $p=0.6608$, the gradient is $-0.0059$ and the curvature $0.2241$. The second step gives $w=0.6930$. Two steps are enough for three digits. Gradient descent with $\eta=0.5$ is at $0.083$ after its first step.

Newton's method needs few steps, but each builds $H$ with about $nd^2$ operations and solves a system with about $d^3$. For some hundred features this is excellent. For a million it is impossible.

### There is only one valley

A function is **convex** if its curvature is never negative in any direction. Then every local minimum is also a global one. Here the curvature in the direction $v$ is

```math
v^\top Hv=\frac1n\sum_{i=1}^{n}p_i(1-p_i)(x_i^\top v)^2\ge0 ,
```

because every factor is at least zero. So the loss is convex. If the columns of $X$ are independent, $Xv$ is not zero for any $v\ne0$, and the curvature is even strictly positive. Then there is at most one minimum. "At most" is important, as we now see.

### Two ways in which the fit fails

**Two equal columns.** If the first two features are identical, raise the weight of one and lower that of the other by the same amount. No prediction changes. The curvature in this direction is zero, $H$ cannot be inverted, and Newton's system has no unique solution. The program checks this before it starts.

**Perfect separation.** Take two examples: $x=-1$ with label $0$ and $x=1$ with label $1$. For the weight $w$, both have the loss $\ln(1+e^{-w})$. It is $0.313$ for $w=1$, $0.0067$ for $w=5$ and $0.000045$ for $w=10$. It falls for ever and never reaches zero. So no finite weight is the best. This happens whenever some weights classify every training example correctly: doubling them makes every loss smaller ([Albert and Anderson, 1984](https://doi.org/10.1093/biomet/71.1.1)). In a program, the weights grow as long as you let it run. The simple Newton routine below does not detect this case.

A penalty on the squared weights repairs both. In the first case it prefers to split the weight equally between the two columns. In the second it stops the growth. One detail remains. The intercept has no penalty. If all labels are the same, it can still go to infinity. Therefore the program requires that both labels occur.

### Numbers that are too large or too small

The direct formula has two traps. For $z=-1000$, $e^{-z}$ is larger than any float64 number. The program computes $e=e^{-\lvert z\rvert}$, which is never above one. It then uses $1/(1+e)$ for $z\ge0$ and $e/(1+e)$ for $z<0$. Multiply the numerator and the denominator of $1/(1+e^{-z})$ by $e^z$ to see that the second form is the same.

The second trap is the logarithm. For $z=40$, the computed $p$ is exactly $1$, and $\ln(1-p)$ is $-\infty$. The loss can be written without $p$. For label $1$ it is $\ln(1+e^{-z})$ and for label $0$ it is $\ln(1+e^{z})$. The function `np.logaddexp(0, z)` computes $\ln(e^0+e^z)$ safely. In the same way, $1-p$ is computed as $\sigma(-z)$ and not by a subtraction.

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

The tests cover all points of this section: the two solvers agree with each other and with scikit-learn, the gradient agrees with finite differences, and the weights on separable data grow with the number of steps. A general solver would in addition make Newton's step shorter when the loss does not fall.

## Softmax regression: more than two classes

### Scores, probabilities and the gradient

With $K$ classes, each class $k$ gets its own weights $w_k$ and its own score $z_k=x^\top w_k$. The weights are the columns of a table $W$, so all scores are $Z=XW$. The **softmax** makes them positive and divides by their sum:

```math
p_k=\frac{e^{z_k}}{\sum_{j=1}^{K}e^{z_j}} .
```

For the scores $(2,1,0)$, the exponentials are $7.39$, $2.72$ and $1$, with the sum $11.11$. The probabilities are $0.665$, $0.245$ and $0.090$. If the second class is right, the loss is $-\ln0.245=1.41$.

For the true class $y$, the loss is $-\ln p_y=\ln\big(\sum_je^{z_j}\big)-z_y$. Differentiate with respect to one score $z_k$. The first part gives $e^{z_k}/\sum_je^{z_j}=p_k$. The second gives $-1$ if $k$ is the true class and $0$ otherwise. In the example, the gradient is $(0.665,\ 0.245-1,\ 0.090)=(0.665,-0.755,0.090)$. The score of the true class should rise and the others should fall.

Write the true classes as a table $Y$ with a one at the right class and zeros elsewhere. As before, each score changes by $x_{ij}$ when a weight changes. So

```math
\nabla_WL=\frac1nX^\top(P-Y).
```

### Computing it safely

The exponential of $1000$ is too large for float64. Subtract the largest score of the row first. This changes nothing, because $e^{z_k-m}=e^{z_k}e^{-m}$ and the common factor $e^{-m}$ cancels. Now the largest exponential is exactly one.

Also compute the *logarithm* of the probability directly: the shifted score minus the logarithm of the sum. If you first compute the probability and then its logarithm, a probability that was rounded to zero gives $-\infty$.

A typical interview question tests exactly this. The scores are $[1000,0,-1000]$ and the third class is right. What are the loss and the gradient? The shifted scores are $[0,-1000,-2000]$. The exponentials are $1$, $0$ and $0$ after rounding. The sum is $1$, and its logarithm is $0$. The loss is $0-(-2000)=2000$. The probabilities are $[1,0,0]$, so the gradient is $[1,0,-1]$. It is finite and useful, although the probability of the right class was rounded to zero. If 500 is added to all scores, the shifted scores are the same, and so are the results.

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

### Many weights give the same model

Add the same vector $c$ to the weights of every class. Each score of an example then grows by the same number $x^\top c$. We have just seen that this changes no probability. So infinitely many tables $W$ describe the same model. We say that the weights are **not identified**.

This has consequences for a program. First, the loss is flat in these directions, so the Hessian cannot be inverted. Statisticians fix the weights of one class, the reference class, at zero. In machine learning one usually adds a penalty.

Second, in each row of $P-Y$ the numbers add up to $1-1=0$. So each row of the gradient also has the sum zero. If gradient descent starts at $W=0$, each row of $W$ keeps the sum zero for ever. This is a good test for a program.

Third, with the penalty $\frac\lambda2\lVert W\rVert^2$ on all classes, the best $W$ has row sums of zero. From any $W$, subtract in each row its mean. The probabilities stay the same, and the sum of the squares becomes smaller, unless the mean was already zero. So the best penalised weights are unique and can be compared with a library. The intercepts without penalty are not unique, so for them compare the probabilities.

### A safe step size

For one example, the second derivatives of the loss with respect to the scores form the table $\mathrm{diag}(p)-pp^\top$. How large can its curvature be? In the direction $v$ it is $\sum_kp_kv_k^2-\big(\sum_kp_kv_k\big)^2$. This is the variance of a random variable that takes the value $v_k$ with probability $p_k$. A variable between $a$ and $b$ has at most the variance $(b-a)^2/4$. And $(b-a)^2\le2(a^2+b^2)\le2\lVert v\rVert^2$. So the curvature is at most $\frac12\lVert v\rVert^2$.

With $z=xW$ for each example, the curvature with respect to the weights is at most half the largest eigenvalue of $X^\top X/n$, plus $\lambda$. One divided by this number is a safe step size. The bound is due to Böhning (1992), in a slightly sharper form.

The laboratory trains three classes with $\lambda=0.01$ and compares with scikit-learn at the same penalty. The probabilities agree up to $5.4\times10^{-8}$ and the penalised weights up to $1.2\times10^{-7}$. The row sums of $W$ are about $3\times10^{-14}$. It also adds a random vector to all classes and confirms that the loss does not change.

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

### What an interviewer asks next

"Why not use the squared error with a sigmoid?" The derivative of $\frac12(p-y)^2$ with respect to $z$ is $(p-y)p(1-p)$. If the model is completely wrong, for example $p=0.0001$ with $y=1$, the factor $p(1-p)$ is almost zero, and the model learns almost nothing. With the logarithmic loss, the derivative is $p-y=-0.9999$. In addition, the squared error of a sigmoid is not convex in $w$.

"Only one percent of the examples are positive. What do you change?" First ask what the model is for. If you need a ranking or a decision, you can keep the loss and move the threshold. You can also give the positive examples a larger weight. But then the outputs are no longer the true probabilities, and you must correct them if someone uses them as such (Chapter 11).

"Could you train one classifier per class instead?" Yes, this is called one-versus-rest. It is simple and can be done in parallel. But the $K$ probabilities do not add up to one, and there can be regions in which no classifier says yes.

## Linear support vector machine

### The idea

For a support vector machine, or **SVM**, the labels are $-1$ and $+1$. The score is $f(x)=w^\top x+b$, and its sign is the prediction. The product $y_if(x_i)$ is positive exactly when example $i$ is right. It is called the **margin** of the example. The SVM wants more than "right": it wants a margin of at least one. The **hinge loss** measures what is missing:

```math
\ell_i=\max\big(0,\ 1-y_if(x_i)\big).
```

A margin of $2$ costs nothing. A margin of $0.5$ costs $0.5$, although the example is classified correctly. A margin of $-1$ costs $2$. The full objective adds a penalty for large weights:

```math
\frac\lambda2\lVert w\rVert^2+\frac1n\sum_{i=1}^{n}\max\big(0,\ 1-y_i(w^\top x_i+b)\big).
```

Why the penalty? The lines $f(x)=1$ and $f(x)=-1$ have the distance $2/\lVert w\rVert$ (Chapter 8 derives it). Small weights therefore mean a wide empty street between the classes.

### Stochastic steps: Pegasos

If the margin is below one, the derivative of the hinge loss with respect to $w$ is $-y_ix_i$. If it is above one, the derivative is zero. Exactly at one there is a corner. There every value between the two is a valid **subgradient**, and we take zero.

The algorithm **Pegasos** looks at one random example at a time and uses the step size $\eta_t=1/(\lambda t)$ in step $t$. The penalty contributes $\lambda w$, so the update of the feature weights is

```math
w\leftarrow\Big(1-\frac1t\Big)w+\frac1{\lambda t}\thinspace y_ix_i\ \text{ if the margin is below one},\qquad
w\leftarrow\Big(1-\frac1t\Big)w\ \text{ otherwise}.
```

Multiply by $t$. Then $tw_{\mathrm{new}}=(t-1)w_{\mathrm{old}}+y_ix_i/\lambda$, or without the last term. The old $(t-1)w_{\mathrm{old}}$ was built in the same way. So after $t$ steps, $w$ is $1/(\lambda t)$ times the sum of all $y_ix_i$ that had a margin below one at their turn. The classifier is made only of examples that caused trouble.

For the penalised objective, the theory guarantees an error that falls roughly like $1/(\lambda t)$, up to a logarithmic factor. Our program has an intercept without penalty, which this guarantee does not cover. So the program compares its final objective with that of a precise solver.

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

### What an interviewer asks next

"Which points matter?" At the solution, the examples with a margin above one have no influence. You could remove them or move them further away on their side, and the solution would stay the same. The others are the **support vectors**.

"Logistic regression or a linear SVM?" Both are linear, and their losses have a similar shape. Logistic regression gives probabilities and every example has some influence. The SVM gives only a score. If you need probabilities, you must fit a second small model on its scores. The accuracy is often similar.

"What does $C$ do?" Many libraries write the objective as $\frac12\lVert w\rVert^2+C\sum_i\ell_i$. Divide it by $Cn$ to get our form with $\lambda=1/(Cn)$. A large $C$ punishes each violation strongly and follows the training data closely. A small $C$ allows violations and gives a wider street.

## Kernel SVM by sequential minimal optimisation

A straight line cannot separate every data set. A **kernel** SVM can draw curved borders. "Implement an SVM with an RBF kernel, without libraries" is one of the hardest classical tasks. So this section goes slowly.

### The problem to solve

A kernel $k(x,x')$ measures how similar two points are. The **RBF kernel** is $e^{-\gamma\lVert x-x'\rVert^2}$. It is $1$ for equal points and goes to $0$ with the distance. The classifier compares a new point with the training points:

```math
f(x)=\sum_{i=1}^{n}y_i\alpha_ik(x_i,x)-\rho .
```

Each training point has a weight $\alpha_i\ge0$, its **multiplier**, and votes for its own label. Points with $\alpha_i=0$ have no vote. The number $\rho$ is the intercept with a minus sign.

Chapter 8 derives which multipliers are best. They solve the **dual problem**. Write $K_{ij}=k(x_i,x_j)$ and $Q_{ij}=y_iy_jK_{ij}$. Then

```math
\min_\alpha\ D(\alpha)=\frac12\alpha^\top Q\alpha-\sum_{i=1}^{n}\alpha_i
\quad\text{with}\quad\sum_{i=1}^{n}y_i\alpha_i=0\quad\text{and}\quad0\le\alpha_i\le C .
```

The upper limit $C$ is the price of a margin violation. The function is convex, so there are no false valleys. But $Q$ has $n^2$ entries, and general solvers for such problems need about $n^3$ operations.

### Why two multipliers move together

The simplest idea is to change one multiplier at a time. The condition $\sum_iy_i\alpha_i=0$ forbids it: if one term changes, the sum is no longer zero. So we must change at least two. **Sequential minimal optimisation**, or SMO, changes exactly two in each step (Platt, 1998).

Choose $i$ and $j$. Add $y_it$ to $\alpha_i$ and subtract $y_jt$ from $\alpha_j$, where $t\ge0$ is the size of the step. The sum changes by $y_iy_it-y_jy_jt=t-t=0$, because $y^2=1$ for both labels. So the condition stays true for every $t$.

### The best step for a pair

Let $G=Q\alpha-\mathbf 1$ be the gradient of $D$, where $\mathbf 1$ is the vector of ones. Along our direction, $D$ is a parabola in $t$. Its slope at $t=0$ is $y_iG_i-y_jG_j$. Its curvature is

```math
Q_{ii}+Q_{jj}-2y_iy_jQ_{ij}=K_{ii}+K_{jj}-2K_{ij} .
```

The labels disappear, because $y_iy_jQ_{ij}=(y_iy_j)^2K_{ij}=K_{ij}$. We give the negative slope a name, the **gain** $g=(-y_iG_i)-(-y_jG_j)$. So

```math
D(\text{after the step})=D-gt+\frac12(K_{ii}+K_{jj}-2K_{ij})t^2 .
```

Set the derivative to zero. The best step is the gain divided by the curvature:

```math
t=\frac{g}{K_{ii}+K_{jj}-2K_{ij}} .
```

Afterwards, shorten $t$ if necessary, so that both multipliers stay between $0$ and $C$. This is called **clipping**. The curvature is the squared distance of the two points in the feature space of the kernel, so it is never negative. It is zero if the two points are equal there. The program then uses $10^{-12}$ instead, and the clipping limits the step.

Here is a complete example. There are two points with labels $+1$ and $-1$, $K_{11}=K_{22}=1$, $K_{12}=0.5$ and $C=10$. Start with $\alpha=(0,0)$, so $G=(-1,-1)$. The gain is $(-1\times-1)-(1\times-1)=1+1=2$. The curvature is $1+1-1=1$. So $t=2$ and $\alpha=(2,2)$. For the first point, $\sum_iy_i\alpha_iK_{i1}=2\times1-2\times0.5=1$. For the second it is $1-2=-1$. So with $\rho=0$ both margins are exactly one, and we are finished after one step. With $C=1$, the step would be clipped to $t=1$.

After a step, only two multipliers are different. The new gradient is the old one plus two columns of $Q$, each times the change of its multiplier. This costs about $n$ operations and not $n^2$.

### Which pair, and when to stop

Not every multiplier can move in both directions. For the role of $i$, $\alpha_i$ must be able to change by $+y_i$. This is possible if $y_i=1$ and $\alpha_i< C$, or if $y_i=-1$ and $\alpha_i>0$. Call these indices $I_{\mathrm{up}}$. For the role of $j$ it is the opposite: $y_j=1$ and $\alpha_j>0$, or $y_j=-1$ and $\alpha_j< C$. Call them $I_{\mathrm{low}}$.

We want a large gain. So take the largest $-y_iG_i$ in $I_{\mathrm{up}}$, call it $m$, and the smallest $-y_jG_j$ in $I_{\mathrm{low}}$, call it $M$. This pair is the **maximal violating pair**, and its gain is $m-M$.

If $m-M\le0$, no allowed pair can improve anything. Every allowed change of the multipliers can be composed of such pair moves. Because the problem is convex, we are then at the solution. In practice we stop when $m-M<\varepsilon$; the library libsvm uses $\varepsilon=0.001$ as its default. For this choice of pairs, it is proved that the algorithm stops after a finite number of steps for every $\varepsilon>0$ (Keerthi and Gilbert, 2002).

The best parabola step without clipping lowers $D$ by $g^2/(2\times\text{curvature})$. So one can choose $j$ to make this larger instead of taking the largest gain. libsvm does this by default and usually needs fewer steps (Fan, Chen and Lin, 2005).

### The intercept

A point with $0<\alpha_i< C$ is called **free**. The theory in Chapter 8 says that it lies exactly on the margin: $y_if(x_i)=1$. We get $\rho$ from the gradient. By definition, $`(Q\alpha)_i=y_i\sum_jy_j\alpha_jK_{ij}=y_i(f(x_i)+\rho)`$. For a free point this is $1+y_i\rho$. So $`G_i=(Q\alpha)_i-1=y_i\rho`$, and after multiplying by $y_i$ we have $\rho=y_iG_i$.

The program takes the average over all free points, which makes rounding errors smaller. If there are none, $-\rho$ can be any number between $m$ and $M$. The program takes the middle, $\rho=-(m+M)/2$.

### Costs and check

One step costs about $n$ operations if the kernel table exists. The number of steps typically grows between linearly and quadratically with $n$. The table for 10,000 points needs $10^8\times8$ bytes, which is 800 MB. libsvm therefore stores only some columns that were used recently. It also ignores for a while the multipliers that rest at $0$ or $C$. A prediction needs one kernel value per support vector. For very large $n$, one replaces the kernel by approximate features and trains a linear model (Chapter 8).

The laboratory uses 300 points in the shape of two moons with noise, $\gamma=2$ and $C=1$. SMO stops after 870 steps with $m-M=9\times10^{-9}$. It finds 88 support vectors, of which 66 are at the limit $C$. Compared with scikit-learn's `SVC`, the multipliers agree up to $7.7\times10^{-7}$ and the intercept up to $1.1\times10^{-9}$. The scores of 400 new points agree up to $1.2\times10^{-7}$. Both reach the dual value $-69.108735$. A second small test has no free points and checks the rule for the intercept in this case.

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

## Decision trees, random forests and boosting

### One split by hand

A decision tree asks questions such as "is $x\le2.5$?" and sends each row to the left or to the right. At the end, a **leaf** gives the answer: the shares of the classes among its training rows.

A good question gives groups that are more uniform. The **Gini impurity** measures how mixed a group is. If class $k$ has the share $p_k$, it is

```math
G=1-\sum_{k}p_k^2 .
```

It is the probability that two rows, drawn at random with replacement, have different classes. A pure group has $1-1^2=0$. A group that is half and half has $1-0.25-0.25=0.5$. Another measure is the entropy $-\sum_kp_k\ln p_k$. In practice the two usually give similar trees.

Take six rows, sorted by their feature $x=1,2,3,4,5,6$, with the classes $0,0,1,0,1,1$. The impurity of all is $0.5$. Now try the threshold $2.5$. The left group has the classes $0,0$ and impurity $0$. The right one has $1,0,1,1$ and impurity $1-(1/4)^2-(3/4)^2=0.375$. The groups contain 2 and 4 rows, so the weighted average is $\frac26\times0+\frac46\times0.375=0.25$. The **gain** is $0.5-0.25=0.25$. The threshold $3.5$ gives two groups with impurity $0.444$, so only a gain of $0.056$.

### Finding the best split quickly

The simple program tries each threshold and counts again each time. This needs about $n^2$ operations per feature. The better way is to sort once and then move one row after another from the right to the left. Only two counters change with each move: the count of this row's class on the left goes up by one, and on the right down by one. After sorting with about $n\log n$ operations, the sweep needs only $n$ steps.

Two details are checked in interviews. A threshold is only possible between two *different* values. If $x$ is $3,3$ at the border, no question can separate the two rows. And both groups must have the smallest allowed size.

The tree then repeats this in each child. It stops at the maximum depth, if the group is pure, or if no split has a positive gain. The last rule has a weakness. Take the four points $(0,0),(0,1),(1,0),(1,1)$ with class 1 exactly when the two numbers differ. No single question helps, so the gain is zero and the tree stops. Two questions would solve the problem perfectly. The tree is **greedy**: it looks only one step ahead.

### Random forest

A single deep tree changes a lot when the training data change a little. A **random forest** trains many trees and averages them. Each tree gets its own sample, a **bootstrap** sample: $n$ rows drawn from the $n$ training rows with replacement. In addition, each split may only look at a few random features, often about $\sqrt d$ of them for classification.

Why the random features? Suppose the error of each of the $B$ trees at a point has the variance $\sigma^2$, and two trees have the correlation $\rho$. The variance of a sum is the sum of all variances and all covariances. There are $B$ variances $\sigma^2$ and $B(B-1)$ covariances $\rho\sigma^2$. The average divides the sum by $B$, so the variance by $B^2$:

```math
\frac{B\sigma^2+B(B-1)\rho\sigma^2}{B^2}=\frac{\sigma^2}B+\frac{(B-1)\rho\sigma^2}B=\rho\sigma^2+\frac{1-\rho}B\sigma^2 .
```

With $\sigma^2=1$ and $\rho=0.3$, ten trees give $0.37$ and a hundred give $0.307$. More trees never go below $0.3$. Only a smaller correlation helps, and random features make the trees more different.

There is a free test. The chance that one draw misses a given row is $1-1/n$. All $n$ draws miss it with probability $(1-1/n)^n$, about $e^{-1}=0.37$. So each row is unknown to about 37 percent of the trees. Let only these trees predict it. This is the **out-of-bag** estimate of the accuracy.

### Gradient boosting

A forest trains its trees independently. **Boosting** trains them one after another, and each new tree corrects what is still wrong.

Take three rows with $x=1,2,3$ and the targets $1,2,6$. Start with the mean, $3$, for all. The residuals, target minus prediction, are $-2,-1,3$. Fit a small tree to these residuals. The best single question is $x\le2.5$, with the leaf values $-1.5$ and $3$. Add only a part of this correction, for example half: the predictions become $2.25$, $2.25$ and $4.5$. The sum of squared errors falls from $14$ to $3.88$. Then compute the new residuals and repeat.

The word "gradient" comes from a more general view. For the loss $\frac12(F-y)^2$, the derivative with respect to the prediction $F$ is $F-y$. The residual $y-F$ is the negative derivative. So each tree is a gradient step, but in the space of predictions and not of weights. For another loss, fit the trees to its negative derivative. For the logarithmic loss, this is $y-p$. The share $\nu$ of the correction that we add is the learning rate.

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

The tests compare the quick split search with a search over all thresholds, check the smallest group size on four rows, and compare the boosted model with scikit-learn. One simplification is visible in `build_tree`: if the random features of a node offer no gain, the node becomes a leaf, even if another feature could help.

### What an interviewer asks next

"Do you need to scale the features?" No. A question such as $x\le t$ uses only the order of the values. If all values are multiplied by 1,000, the threshold is too.

"How are missing values handled?" The boosting libraries try at each split to send all missing values to the left and then to the right, and keep the better direction. The classical CART method looks for a second feature that splits the rows in a similar way.

"Why does boosting overfit more easily than a forest?" Each round of boosting reduces the training error further, and in the end it fits noise. So the number of rounds is chosen on validation data. More trees in a forest only make the average more stable.

"Can you trust the feature importances?" With caution. The sum of the gains favours features with many different values, because they offer many thresholds. A better way is to shuffle one feature in held-out data and to measure how much worse the model becomes. But if two features are strongly related, the model can use the other one, and both look unimportant.

## Pruning a tree

### The price of a leaf

A tree that grows until every leaf is pure learns the noise. We could stop early, for example at depth 4. But a split without much gain may lead to a very good one below it. A better way is to grow a large tree first and then to cut branches that are not worth their size. This is **cost-complexity pruning** (Breiman and others, 1984).

Give each node $t$ the risk $R(t)$: its share of all training rows times its impurity. The risk of a tree $T$ is the sum over its leaves. Then every leaf costs a price $\alpha$:

```math
R_\alpha(T)=R(T)+\alpha\times(\text{number of leaves of }T).
```

For $\alpha=0$ the large tree is best. For a very high price only the root remains.

### The weakest link

Look at an inner node $t$ and the branch $T_t$ below it. The branch has the risk $R(T_t)$ and $\ell_t$ leaves. If we replace it by one leaf, the risk rises by $R(t)-R(T_t)$, and we save the price of $\ell_t-1$ leaves. Cutting is worthwhile when $\alpha(\ell_t-1)\ge R(t)-R(T_t)$, so from the price

```math
g(t)=\frac{R(t)-R(T_t)}{\ell_t-1}
```

on. This is the increase of the risk per saved leaf. If the price rises slowly from zero, the node with the smallest $g(t)$ is cut first. It is the **weakest link**. Then the numbers of the nodes above it must be computed again, and we repeat until only the root is left.

Here is an example. The root has the risk $0.50$. Its left child A has the risk $0.10$ and two leaves with $0.02$ each. Its right child is a leaf with $0.10$. The whole tree has 3 leaves and the risk $0.14$. For A, $g=(0.10-0.04)/(2-1)=0.06$. For the root, $g=(0.50-0.14)/(3-1)=0.18$. So A is cut first, at the price $0.06$. Now the tree has 2 leaves and the risk $0.20$. The root has the new value $g=(0.50-0.20)/1=0.30$. The path is therefore: the full tree below $0.06$, the tree with two leaves from $0.06$ to $0.30$, and only the root above.

Breiman and others proved that this simple procedure finds the best subtree for *every* price. The trees are nested: each one is part of the previous one.

### Choosing the price

Use cross-validation. In each interval between two prices, the tree is the same. So it is enough to test one price per interval. The usual choice is the geometric mean, here $\sqrt{0.06\times0.30}=0.134$. Take the price with the smallest error. A more careful rule takes the simplest tree whose error is at most one standard error above the smallest.

The laboratory takes a finished tree with 55 leaves from scikit-learn and computes the path. It finds 22 different prices. scikit-learn lists 23, because it cuts two equally weak links one after the other and writes the same price twice. After removing the repetition, all numbers agree up to $4\times10^{-19}$. The program computes all $g(t)$ again after each cut. This is simple and fast enough for some thousand nodes. A faster program updates only the nodes above the cut.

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

## Histogram boosting with second derivatives

The boosting program above is simple, but slow, and it uses only the first derivative. XGBoost, LightGBM and scikit-learn's histogram version use two improvements. They use the curvature to choose the leaf values, and they group the feature values into bins.

### The value of a leaf

We add a new tree to the current scores $F_i$. For each row, let $g_i$ be the first and $h_i$ the second derivative of its loss with respect to $F_i$. For the logarithmic loss they are $g_i=p_i-y_i$ and $h_i=p_i(1-p_i)$, as in logistic regression. If the tree adds $w$ to the score of this row, the loss changes by approximately $g_iw+\frac12h_iw^2$.

All rows in one leaf receive the same $w$. Let $G$ be the sum of their $g_i$ and $H$ the sum of their $h_i$. Add a penalty $\frac\lambda2w^2$ for large values. The leaf contributes

```math
Gw+\frac12(H+\lambda)w^2 .
```

The derivative is $G+(H+\lambda)w$. It is zero at $`w^*=-G/(H+\lambda)`$. Insert this value: the first term is $-G^2/(H+\lambda)$ and the second $+\frac12G^2/(H+\lambda)$. Together the leaf lowers the objective by $\frac12G^2/(H+\lambda)$.

A split replaces one leaf by two. So its gain is what the two children achieve minus what the parent achieves, minus a fixed price $\gamma$ for the additional leaf:

```math
\mathrm{Gain}=\frac12\Big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\Big]-\gamma .
```

An example: four rows have the labels $0,0,1,1$, and all current probabilities are $0.5$. Then $g=0.5,0.5,-0.5,-0.5$ and every $h=0.25$. Split in the middle with $\lambda=1$ and $\gamma=0$. On the left, $G_L=1$ and $H_L=0.5$, so the leaf value is $-1/1.5=-0.667$. On the right it is $+0.667$. The parent has $G=0$ and achieves nothing. The gain is $\frac12(1/1.5+1/1.5)=0.667$.

If the model is already sure about all rows of a leaf, every $h_i$ is almost zero, so $H$ is small. Without $\lambda$, the value $-G/H$ could then become huge because of one wrong label. The penalty prevents this. So does a smallest allowed $H$ per child, which XGBoost calls `min_child_weight`.

The approximation with the true second derivative does not guarantee that the training loss falls in each round, although it usually does. A guarantee is possible: replace each $h_i$ by $1/4$, its largest possible value. Then the parabola lies everywhere above the true loss, so a lower parabola means a lower loss.

### Bins instead of all thresholds

Sorting each feature in each node is expensive. Instead, divide each feature once into at most $B$ bins, for example 255, with about the same number of rows. Replace each value by the number of its bin. In a node, go through the rows once and add up $g$ and $h$ in each bin. This table is the **histogram**. Then only the $B-1$ borders between the bins must be tested. Adding up the bins from the left gives $G_L$ and $H_L$ at each border, and $G_R=G-G_L$.

There is a second trick. Each row of the parent goes to exactly one child. So for each bin, the parent's sum is the sum of the two children. Suppose the parent has the sums $(3,-1,2)$ and the smaller child $(1,0,2)$. Then the larger child must have $(2,-1,0)$. We do not need to look at its rows at all. This is called **histogram subtraction**.

How much does it save? A row is only visited when it falls into the smaller child. The smaller child has at most half the rows of its parent. Starting with $n$ rows, halving is possible at most $\log_2n$ times. So with the root, a row is visited at most $1+\log_2n$ times per tree, no matter how unbalanced the tree is.

Missing values get their own bin. At each border, compute the gain with this bin on the left and on the right, and keep the better side.

### What the laboratory shows

It trains 100 trees of depth 3 on 2,000 examples, with 32 bins, $\lambda=1$ and the learning rate $0.1$. The histogram from subtraction agrees with one that was computed directly, up to $3.6\times10^{-14}$. For the first tree, the sum of the gains is $535.753943$, and this is exactly how much the approximate objective falls. The training loss falls in every round, from $0.6422$ to $0.2153$. On 1,000 test examples the loss is $0.2683$ and the accuracy $0.902$. scikit-learn with the same settings has $0.2680$ and $0.902$.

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

### Which direction contains the most variation?

Take the four points $(2,1)$, $(1,2)$, $(-2,-1)$ and $(-1,-2)$. They lie roughly along the diagonal. If we may keep only one number per point, its position along the diagonal is a good choice. **Principal component analysis**, or PCA, finds such directions.

First subtract the mean of each feature. Here the means are already zero. A direction is a vector $u$ with length one. The position of a point $x$ along it is $x^\top u$. The variance of these positions is

```math
\frac1n\lVert Xu\rVert^2=\frac1n(Xu)^\top(Xu)=u^\top\Big(\frac1nX^\top X\Big)u=u^\top\Sigma u .
```

The table $\Sigma=X^\top X/n$ is the covariance matrix. PCA looks for the $u$ of length one that makes $u^\top\Sigma u$ as large as possible. Without the fixed length the question would make no sense: twice the vector gives four times the variance.

In the example,

```math
\Sigma=\frac14\begin{pmatrix}4+1+4+1&2+2+2+2\\ 2+2+2+2&1+4+1+4\end{pmatrix}=\begin{pmatrix}2.5&2\\ 2&2.5\end{pmatrix}.
```

Its eigenvectors are $(1,1)/\sqrt2$ with the eigenvalue $4.5$ and $(1,-1)/\sqrt2$ with $0.5$. So the diagonal contains $4.5/5=90$ percent of the variance.

### Why the largest eigenvector wins

The matrix $\Sigma$ is symmetric. So it has $d$ eigenvectors $v_1,\ldots,v_d$ of length one that are perpendicular to each other. Sort them by their eigenvalues, the largest first. Write any direction as a mixture $u=\sum_ja_jv_j$. Because the length is one, $\sum_ja_j^2=1$. Then

```math
u^\top\Sigma u=\sum_{j=1}^{d}a_j^2\lambda_j .
```

The numbers $a_j^2$ are positive or zero and add up to one. So this is a weighted average of the eigenvalues, and an average is never larger than the largest value. We reach it by giving all the weight to $v_1$. For the second direction, we require that it is perpendicular to the first. This removes $v_1$ from the mixture, and the best choice is $v_2$. If two eigenvalues are equal, several choices are equally good.

### How to compute it

One could build $\Sigma$ and compute its eigenvectors. As in linear regression, this squares the condition number. It is more precise to use the singular value decomposition of the centred data, $X=USV^\top$. Then $X^\top X=VS^2V^\top$, because $U^\top U$ is the identity. So the columns of $V$ are the directions, and the variance along direction $j$ is $s_j^2/n$, where $s_j$ is the $j$-th singular value.

### What is lost

Keep the first $k$ positions of each point and build the point again from them. In the example with $k=1$, the point $(2,1)$ has the position $3/\sqrt2=2.12$ and becomes $(1.5,1.5)$. The squared error is $0.5^2+0.5^2=0.5$. The other points give the same. The mean is $0.5$, which is exactly the eigenvalue that we threw away. In general, the mean squared error is the sum of the omitted eigenvalues, $\sum_{j>k}\lambda_j$. No other linear method with $k$ numbers per point has a smaller error.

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

The test takes absolute values before it compares the directions. If $v$ is an eigenvector, so is $-v$, and libraries choose the sign differently. Another small difference: scikit-learn divides by $n-1$ and not by $n$.

"Should you standardise first?" If the features have different units, usually yes. Otherwise a length in millimetres has a million times the variance of the same length in metres. "Is PCA good before a classifier?" Not always. It keeps the directions with much variation, and it does not know the labels. The direction that separates the classes can have little variation. "What about an autoencoder?" A linear one with squared error finds the same space, but not necessarily the same directions. One with nonlinear layers can also follow curved shapes.

## Gaussian mixtures and the EM algorithm

### The model and its difficulty

Suppose that the heights of a group of animals come from two species. Nobody noted the species. A **Gaussian mixture** describes such data. There are $K$ groups. Group $k$ has the share $\pi_k$, the mean $\mu_k$ and the covariance $\Sigma_k$. To create a point, first draw a group and then a point from its normal distribution. The density of a point is

```math
p(x)=\sum_{k=1}^{K}\pi_k\mathcal N(x\mid\mu_k,\Sigma_k),
```

where $\mathcal N(x\mid\mu,\Sigma)$ is the density of the normal distribution.

If we knew the group of each point, the fit would be easy: compute the mean and the covariance of each group. If we knew the parameters, we could guess the groups. We know neither. **Expectation–maximisation**, or EM, alternates between the two.

### E-step: who belongs to whom?

Use Bayes' rule. The probability that point $i$ came from group $k$ is

```math
r_{ik}=\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_{j=1}^{K}\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)} .
```

These numbers are called **responsibilities**. For each point they add up to one. Take two groups with equal shares, variance one and the means $0$ and $4$. The point $x=1$ has the densities $0.2420$ and $0.0044$. So it belongs to the first group with probability $0.2420/0.2464=0.982$.

### M-step: fit the groups again

Now treat the responsibilities as weights. Group $k$ has the total weight $N_k=\sum_ir_{ik}$. Then

```math
\pi_k=\frac{N_k}n,\qquad\mu_k=\frac{\sum_ir_{ik}x_i}{N_k},\qquad
\Sigma_k=\frac{\sum_ir_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top}{N_k} .
```

These are the normal formulas for a share, a mean and a covariance, only with weights. For example, a group has the responsibility $3/4$ for the point $0$ and $1/4$ for the point $4$. Its weight is $1$. The new mean is $\frac34\times0+\frac14\times4=1$. The new variance is $\frac34(0-1)^2+\frac14(4-1)^2=3$. Note that the *new* mean is used here.

### Why the likelihood never falls

This is a popular question. Take one point and write $a_k=\pi_k\mathcal N(x\mid\mu_k,\Sigma_k)$. We want $\ln\sum_ka_k$ to grow. The logarithm of a sum is hard to handle. So we use a trick: multiply and divide by any positive weights $r_k$ that add up to one.

```math
\ln\sum_ka_k=\ln\sum_kr_k\frac{a_k}{r_k}\ \ge\ \sum_kr_k\ln\frac{a_k}{r_k}.
```

The inequality holds because the logarithm bends downward: the logarithm of an average is at least the average of the logarithms (Jensen's inequality). So the right side is a **lower bound**.

The E-step chooses $r_k=a_k/\sum_ja_j$. Then all ratios $a_k/r_k$ are the same number, and the inequality becomes an equality. The bound touches the true value. The M-step holds the $r_k$ fixed and chooses the parameters that make the bound as large as possible. The true value is at least as large as the bound, so it cannot be lower than before.

The bound also explains the formulas of the M-step. For one feature, the terms with $\mu_k$ are $-\sum_ir_{ik}(x_i-\mu_k)^2/(2\sigma_k^2)$. Set the derivative to zero: $\sum_ir_{ik}(x_i-\mu_k)=0$. This gives the weighted mean.

The argument does not say that EM finds the best solution. It can stop at a poor one, so run it from several starts. The method goes back to [Dempster, Laird and Rubin (1977)](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x).

### The likelihood can become infinite

Let one group sit exactly on one data point and make its variance smaller and smaller. Its density at this point grows without limit. The other groups explain the other points. So the likelihood has no maximum, and EM can run into this trap. The usual protection is to add a small number, such as $10^{-6}$, to the diagonal of each covariance. Strictly speaking, this changes the M-step, and the proof above no longer applies exactly. In the laboratory the likelihood still never falls.

There is a connection to $k$-means. Give all groups the same variance $\sigma^2$ in all directions and let it go to zero. Then each point belongs entirely to the nearest mean, and EM becomes $k$-means.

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

"How do you choose $K$?" Compare the likelihood on held-out data, or use the BIC, which subtracts a price for each parameter. Then look at whether the groups make sense.

### When the numbers become too small

In many dimensions, densities are tiny. The logarithm of the normal density is

```math
\ln\mathcal N(x\mid\mu,\Sigma)=-\frac d2\ln(2\pi)-\frac12\ln\lvert\Sigma\rvert-\frac12(x-\mu)^\top\Sigma^{-1}(x-\mu) .
```

Here $\lvert\Sigma\rvert$ is the determinant. For a typical point of the standard normal distribution, the last product is about $d$. So the logarithm is about $-\frac d2(\ln(2\pi)+1)=-1.42d$. In float64, $e^{-745}$ is the smallest positive number, and smaller ones become zero. This is reached at about $d=525$. Then all densities are zero, and the responsibilities are $0/0$, which gives `nan`.

So stay with logarithms. Compute $\ln\pi_k+\ln\mathcal N_k$ for each group. Subtract the largest, take exponentials, add them up and take the logarithm. This is the function **log-sum-exp**, the same trick as for the softmax. It also gives the log-likelihood of the point without extra work.

A second rule is never to invert $\Sigma$. Use the **Cholesky decomposition** $\Sigma=LL^\top$ with a triangular $L$ (Chapter 1). Then $\ln\lvert\Sigma\rvert=2\sum_i\ln L_{ii}$, and the last product is $\lVert z\rVert^2$, where $z$ solves the triangular system $Lz=x-\mu$. If $\Sigma$ is not a valid covariance, the decomposition stops with an error. This is useful: you see the problem at once.

If the total weight $N_k$ of a group goes to zero, do not divide by it. Place the group at a new position instead. One round of EM costs about $nKd^2+Kd^3$ operations. With diagonal covariances it is only $nKd$.

The laboratory uses $d=800$. The logarithms are about $-1136$. The simple program gives only `nan`, and the one with logarithms gives valid probabilities.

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

### From Bayes' rule to a straight border

Logistic regression models the label directly. **Discriminant analysis** goes the other way. It describes how the points of each class are distributed, and then uses Bayes' rule. Class $k$ has the prior share $\pi_k$, and its points follow a normal distribution with mean $\mu_k$ and covariance $\Sigma_k$. Choose the class with the largest $\pi_k\mathcal N(x\mid\mu_k,\Sigma_k)$. Take the logarithm and leave out what is equal for all classes:

```math
\delta_k(x)=\ln\pi_k-\frac12\ln\lvert\Sigma_k\rvert-\frac12(x-\mu_k)^\top\Sigma_k^{-1}(x-\mu_k) .
```

This contains squares of $x$, so the borders are curved. The method is called **quadratic** discriminant analysis, QDA.

Now suppose that all classes have the same covariance $\Sigma$. Multiply out the last term: $-\frac12x^\top\Sigma^{-1}x+x^\top\Sigma^{-1}\mu_k-\frac12\mu_k^\top\Sigma^{-1}\mu_k$. The first part is the same for all classes and can be left out, and so can the determinant. What remains is linear in $x$:

```math
\delta_k(x)=x^\top\Sigma^{-1}\mu_k-\frac12\mu_k^\top\Sigma^{-1}\mu_k+\ln\pi_k .
```

This is **linear** discriminant analysis, LDA.

An example with one feature: the classes have the means $0$ and $4$ and variance $1$. Then $\delta_0=\ln\pi_0$ and $\delta_1=4x-8+\ln\pi_1$. With equal shares, the border is at $4x=8$, so $x=2$, in the middle. If 90 percent belong to class 0, the border is at $4x=8+\ln(0.9/0.1)=10.2$, so $x=2.55$. The model needs stronger evidence for the rare class.

### How to choose between the methods

For two classes, $\delta_1-\delta_0$ is a linear function of $x$, and the probability of class 1 is $\sigma(\delta_1-\delta_0)$. This is the form of logistic regression. The difference is how the weights are found. LDA computes them from means and a covariance, without iterations. If the classes are really normal with a common covariance, it needs fewer examples. If not, for example with strong outliers, logistic regression is usually safer.

QDA needs one covariance per class with $d(d+1)/2$ numbers. For 100 features these are 5,050 per class. With little data the estimate is poor, or the matrix cannot be inverted. A common remedy is to mix each covariance with the common one or with a diagonal one.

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

The program estimates the common covariance from the distances to the own class mean and divides by $n-K$, because $K$ means were estimated. For clarity it uses the inverse; with many features, solve a linear system instead.

## DBSCAN: clusters of any shape

### The idea on a line

$k$-means needs the number of clusters and prefers round ones. **DBSCAN** (Ester and others, 1996) says instead: a cluster is a region where points lie densely. It has two settings: a radius $\varepsilon$ and a number $m$. A point is a **core point** if at least $m$ points, including itself, lie within the distance $\varepsilon$.

Take the points $0,1,2,3$ and $10$ on a line, with $\varepsilon=1$ and $m=3$. The point $1$ has the neighbours $0,1,2$, so it is a core point. So is $2$, with $1,2,3$. The point $0$ has only $0$ and $1$ and is not a core point. But it lies next to the core point $1$, so it belongs to the cluster as a **border point**. The same is true of $3$. The point $10$ is alone. It is **noise** and belongs to no cluster.

### The algorithm is a graph search

Connect two core points if their distance is at most $\varepsilon$. The connected parts of this graph are the clusters. Then add to each cluster the border points near its core points. All other points are noise.

So the program is a search in a graph (Chapter 113). Start at a core point without a label and give it a new number. Visit all its neighbours and give them the same number. Continue only from those that are core points themselves. A border point gets a label, but the search does not go on from it. This condition is the detail that is most often forgotten. Without it, two clusters could be joined through a border point.

### What is certain and what is not

The core points, their division into clusters and the noise do not depend on the order in which the points are visited. They follow from the graph alone. A border point can be an exception. If it lies near core points of two clusters, the cluster that reaches it first gets it. So a test must compare the core points and the noise, and must accept other numbers for the clusters.

A single $\varepsilon$ means a single density. If one cluster is dense and another thin, no $\varepsilon$ may fit both. The methods OPTICS and HDBSCAN were made for this.

### Costs and settings

The simple program computes all distances, about $n^2d$ operations. The laboratory stores the whole table, which is fine for some thousand points. A search tree finds neighbours faster in few dimensions, but not in the worst case (Schubert and others, 2017). To choose $\varepsilon$, fix $m$, for example $2d$. Compute for each point the distance to its $(m-1)$-th nearest other point. Sort these distances and draw them. Often the curve has a bend: before it lie the points in clusters, after it the noise. Take $\varepsilon$ near the bend.

The laboratory has three clusters and 60 scattered points. With $\varepsilon=0.25$ and $m=8$ it finds 3 clusters, 513 core points, 38 border points and 59 noise points. The core points, their clusters and the noise agree with scikit-learn.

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

## Evaluation from scratch

### ROC AUC

A classifier gives each example a score. The **AUC** is the probability that a random positive example has a higher score than a random negative one. A tie counts one half.

Take four examples with the scores $0.9$ (positive), $0.7$ (negative), $0.6$ (positive) and $0.2$ (negative). There are $2\times2=4$ pairs. The positive $0.9$ wins against both negatives. The positive $0.6$ loses against $0.7$ and wins against $0.2$. That is 3 of 4, so the AUC is $0.75$.

Comparing all pairs needs $n_+n_-$ steps, where $n_+$ and $n_-$ are the numbers of positives and negatives. Sorting is faster. Give the smallest score the rank 1, the next the rank 2 and so on. The positives in the example have the ranks $2$ and $4$, with the sum $R_+=6$. The rank of a positive counts everything up to it: the negatives below it, and the positives up to and including itself. For all positives together, the second part is $1+2+\cdots+n_+=n_+(n_++1)/2$. What is left is the number of won pairs. So

```math
\mathrm{AUC}=\frac{R_+-n_+(n_++1)/2}{n_+n_-} .
```

In the example it is $(6-3)/4=0.75$. With ties, all equal scores get the average of their ranks. This gives exactly the one half per tie.

### Precision, recall and average precision

Suppose we flag the $k$ examples with the highest scores. **Precision** is the share of the flagged examples that are positive. **Recall** is the share of all positives that were flagged. The **average precision** goes down the sorted list and averages the precision at the position of each positive. In the example, the sorted list is positive, negative, positive, negative. The precision at the two positives is $1/1$ and $2/3$. The average is $0.833$. Chapter 11 implements it, treats ties, and explains when it says more than the AUC.

### Cross-validation

To use all data for both training and testing, divide the rows at random into $k$ parts, the **folds**. Train on $k-1$ of them, test on the last, and do this $k$ times.

The most frequent mistake is made before the loop. Suppose you standardise the features with the mean of *all* rows. Then the test rows have influenced the training. This is **leakage**, and the result is too optimistic. It is small for a mean, but can be very large if you select features with the help of the labels. So every step that learns something from data belongs inside the loop, on the training folds only.

Random folds are wrong if rows belong together, for example several pictures of the same patient. Then all rows of one patient must be in the same fold. With data over time, train on the past and test on the future (Chapters 7 and 53).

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

## Tests that need no library

### The problem

Comparing with scikit-learn is a good test, but it checks only the inputs that you tried. And sometimes there is no library to compare with. There is another way. Often we do not know the right output, but we do know how it must *change*, or not change, when the input changes. This is called **metamorphic testing** (Chen and others, 2018).

### Two rules for every weighted loss

Suppose that each example has a weight $s_i$, and the objective is

```math
\frac{\sum_is_i\ell_i(w)}{\sum_is_i}+\text{penalty}(w).
```

The first rule is that the order of the rows does not matter. Shuffle them, and the fitted weights must be the same up to rounding.

The second rule is that an example with weight 2 is the same as two copies with weight 1. Both add $2\ell_i$ above and $2$ below.

The second rule finds a bug that a library comparison can miss. Suppose the program divides by the number of rows $n$ and not by the sum of the weights. If all weights are one, both are equal, and the program agrees perfectly with scikit-learn. With other weights, the penalty suddenly has the wrong strength. In the laboratory, the right program gives the same result for doubled weights and doubled rows, up to $10^{-16}$. The wrong one differs by $0.10$. Both pass the test with shuffled rows. So one rule is not enough.

### Rules for other methods

A tree asks only about the order of the values. So replace a feature $x$ by $e^{3x}$, or by $x^3$, which keeps the order. The training rows must fall into the same leaves. New rows can be an exception. The threshold lies in the middle between two training values, and the middle of the changed values is not the changed middle. A new point exactly in this gap can go to the other side. In the laboratory, all 300 training rows get the same answer, and so do 99.6 percent of 500 new ones. A test must allow for this.

PCA subtracts the mean. So moving all points by the same vector must not change the directions. A program that forgets the mean passes many tests in which the data happen to be centred. Here it fails clearly: the directions change by $0.50$, compared with $3\times10^{-16}$ for the right program.

There are more such rules. Rotating all points does not change the groups of $k$-means from the same rotated start, and does not change nearest neighbours. Renaming the classes only renames the predictions of a classifier that treats all classes alike.

### Inputs that break the formulas

A good candidate names them without being asked. If only one class occurs, logistic regression without penalty has no solution, and the AUC is not defined. If a feature is constant, standardising divides by zero. If two points are equal, the curvature in SMO is zero. If there are fewer rows than features, the normal equations have no unique solution. In $k$-means a cluster can lose all its points. Scores can be tied.

Random algorithms need a fixed seed, so that an error can be repeated. The allowed difference should come from the standard error, for example four standard errors. A limit chosen only because the test passes will fail with the next seed.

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

## What each method costs

The table uses $n$ training rows, $d$ features, $K$ classes or clusters, $T$ iterations or trees and $B$ bins. The memory is what is needed in addition to the data. The notation $O(nd)$ means "at most proportional to $nd$ for large inputs".

| Method | Training time | Time per prediction | Memory |
|---|---|---|---|
| Least squares by QR or SVD | $O(nd^2)$ | $O(d)$ | $O(nd)$ |
| Gradient descent, full data | $O(Tnd)$, $T\approx\kappa\ln(1/\epsilon)$ | $O(d)$ | $O(n+d)$ |
| Logistic regression, Newton | $O(T(nd^2+d^3))$ | $O(d)$ | $O(n+d^2)$ |
| Softmax regression, gradient descent | $O(TndK)$ | $O(dK)$ | $O(nK+dK)$ |
| Kernel SVM by SMO | about $O(n^2d)$ to $O(n^3)$ | $O(n_{\mathrm{SV}}d)$ | $O(n^2)$, less with a cache |
| Tree with exact splits | $O(dn\log n)$ per level | $O(\mathrm{depth})$ | $O(n)$ |
| Histogram boosting | $O(nd\log B)$ once, $O(nd)$ per level | $O(T\cdot\mathrm{depth})$ | $O(nd)$ bins, $O(dB)$ per node |
| PCA by SVD | $O(nd\min(n,d))$ | $O(dk)$ | $O(nd)$ |
| Gaussian mixture, full covariances | $O(T(nKd^2+Kd^3))$ | $O(Kd^2)$ | $O(nK+Kd^2)$ |
| $k$-means | $O(TnKd)$ | $O(Kd)$ | $O(n)$ in chunks |
| $k$-nearest neighbours, all distances | none | $O(nd)$ | $O(n)$ per query |
| DBSCAN, all distances | $O(n^2d)$ | not defined | $O(n)$ row by row |

The number $n_{\mathrm{SV}}$ counts the support vectors, and $k$ in the row of PCA the directions that are kept.

### Fast code without filling the memory

A Python loop over the rows is slow, because each round has a fixed overhead. One matrix product does the same work in optimised compiled code. This is called **vectorisation**.

There is a trap. To compute all distances between 500 queries and 2,000 points with 32 features, many people write `Q[:, None, :] - R[None, :, :]`. This creates a table with $500\times2{,}000\times32$ numbers of 8 bytes, 256 MB. For 3,000 queries it is 1.5 GB. Multiply out the square instead:

```math
\lVert q-r\rVert^2=\lVert q\rVert^2-2q^\top r+\lVert r\rVert^2 .
```

Now one matrix product $QR^\top$ gives all the middle terms, and the table has only $500\times2{,}000$ numbers. If you process 256 queries at a time, the memory stays at 4.1 MB, no matter how many queries there are. For the nearest neighbour, $\lVert q\rVert^2$ is the same for all points and can be left out.

The formula has a price. If $q$ and $r$ are almost equal, large numbers are subtracted, and rounding can even give a small negative result. Replace negative values by zero before you take a root (Chapter 60).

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

**"Implement $k$-means. What can go wrong?"** Repeat two steps. Assign each point to the nearest centre. Move each centre to the mean of its points. Neither step can increase the sum of squared distances, and there are only finitely many ways to assign the points, so it stops. But it can stop at a poor solution. Choose the first centres far apart with $k$-means++ and use several starts (Chapter 60). If a cluster loses all points, give it a new centre. The method prefers round clusters of similar size and reacts to outliers and to the scale of the features.

**"The weights of your logistic regression are huge, and the training loss is almost zero. What happened?"** The classes can probably be separated perfectly. Then no finite weights are the best, and they grow as long as you train. First look for a feature that reveals the label, for example one that was recorded after the event. If there is none, add a penalty.

**"When would you choose naive Bayes?"** For example, for texts with many words and few examples. It assumes that the features are independent within each class. This is rarely true, but it leaves few numbers to estimate, and training needs only one pass. The probabilities are often too extreme, because related words count as separate evidence.

**"Is the out-of-bag error of a random forest a fair estimate?"** Mostly. Each row is predicted only by trees that have not seen it. These are about 37 percent of the trees, so for a small forest the estimate is somewhat too pessimistic. It is not fair if rows belong together, for example several rows of one person. Then a tree may know a very similar row. It is also too optimistic if you choose the settings with it and report the same number.

**"Boosted trees or a neural network for a table of customers?"** I would start with boosted trees. They handle different scales, missing values and interactions with little preparation, and they are strong on many such tasks. A neural network becomes interesting if there are texts, images or sequences, categories with very many values, or very large data. I would compare both on the same split.

## Hard interview questions with worked answers

**Q1. "Implement an SVM with an RBF kernel. Why can you not change one multiplier alone, and how do you know that you are finished?"** The dual problem has the condition $\sum_iy_i\alpha_i=0$. Changing one multiplier would break it. So I move a pair: $\alpha_i$ by $y_it$ and $\alpha_j$ by $-y_jt$. The objective is a parabola in $t$, and the best $t$ is the gain divided by $K_{ii}+K_{jj}-2K_{ij}$. Then I clip it to the limits $0$ and $C$. I keep the gradient up to date with two columns of the kernel table. As the pair I take the largest $-y_iG_i$ among those that may move up and the smallest among those that may move down. If the difference is below a small tolerance, no pair can improve anything, and because the problem is convex, this is the solution. The intercept comes from the points with $0<\alpha_i< C$, which lie exactly on the margin.

**Q2. "Your own gradient boosting is twenty times slower than LightGBM on ten million rows. Where does the time go?"** Measure first, but I expect it in the search for splits. If the program sorts each feature in each node, it needs about $n\log n$ operations per feature. Bins need only one pass over the rows. Next comes histogram subtraction, which reads only the smaller child. Then come the memory layout, because small integers fit better into the cache, and the use of several cores for one tree. The trees themselves must be built one after another. LightGBM also grows the best leaf first, can sample rows by the size of their gradient, and can join features that are rarely nonzero together (Chapter 9).

**Q3. "Your weighted logistic regression agrees with scikit-learn when all weights are one, and otherwise not. What is the bug?"** Probably the loss is divided by the number of rows and not by the sum of the weights. Then the penalty has the wrong strength as soon as the weights are different. It could also be a different definition of the penalty in the library, so I would write down both formulas. A test without a library finds the bug: an example with weight 2 must give the same result as two copies.

**Q4. "Gradient descent for least squares works with the learning rate 0.01 and explodes with 0.02. Explain it, and repair it without guessing."** The error along each eigenvector of $H=X^\top X/n$ is multiplied by $1-\eta\lambda$ in each step. This is stable only for $\eta< 2/\Lambda$, where $\Lambda$ is the largest eigenvalue. So $\Lambda$ lies between $100$ and $200$. I estimate it with a few rounds of power iteration and use $\eta=1/\Lambda$. In addition I standardise the features, because this often makes the condition number smaller, and then fewer steps are needed.

**Q5. "Your DBSCAN agrees with scikit-learn except for a few points. Is it wrong?"** Not necessarily. The core points, their clusters and the noise must agree, after renaming the clusters. A border point near two clusters may go to either. So I check whether all differences are such points. If not, I look at the definitions: scikit-learn counts the point itself as a neighbour and includes the distance $\varepsilon$ exactly.

**Q6. "You fit a Gaussian mixture to embeddings with 500 dimensions and get NaN after the first E-step."** The densities are about $e^{-1.42\times500}=e^{-710}$ or smaller. For some points they are rounded to zero for all groups, and then I divide zero by zero. One such point is enough: its NaN enters every weighted mean. I compute with logarithms and log-sum-exp, and I use a Cholesky decomposition instead of an inverse. There is a second problem. One full covariance has $500\times501/2=125{,}250$ numbers. A group with fewer than 501 points has a covariance that cannot be inverted. So I add a small number to the diagonal, or use diagonal or common covariances, or reduce the dimension first.

**Q7. "How do you decide how much of a tree to cut?"** Every leaf gets a price $\alpha$. For each inner node, compute by how much the risk grows per saved leaf if its branch is cut. Cut the smallest first and repeat. This gives a short list of nested trees with the prices at which they change. Cross-validation estimates the error for one price in each interval. I take the best, or the simplest tree within one standard error of the best.

## Exercises

**Exercise 148.1.** Show that the gradient of the logistic loss is $\frac1nX^\top(p-y)$.

*Solution.* Start with one example. Its score is $z=x^\top w$ and its loss is $\ell=-y\ln\sigma(z)-(1-y)\ln(1-\sigma(z))$. The derivative of the sigmoid is $\sigma(1-\sigma)$. So the derivative of $\ln\sigma$ is $\sigma(1-\sigma)/\sigma=1-\sigma$, and that of $\ln(1-\sigma)$ is $-\sigma(1-\sigma)/(1-\sigma)=-\sigma$. Insert both: $-y(1-\sigma)+(1-y)\sigma=-y+y\sigma+\sigma-y\sigma=\sigma-y$. With $p=\sigma(z)$ this is $p-y$. By the chain rule, multiply by the derivative of $z$ with respect to $w$, which is $x$. So one example gives $(p-y)x$. The average over all rows is $\frac1n\sum_i(p_i-y_i)x_i$, and this is $\frac1nX^\top(p-y)$.

**Exercise 148.2.** In the random-forest variance formula, what happens as $B\to\infty$ with $\rho=0.3$? What reduces the limit?

*Solution.* The formula is $\rho\sigma^2+(1-\rho)\sigma^2/B$. The second part goes to zero, and $0.3\sigma^2$ remains. More trees cannot remove it. The limit becomes smaller if the trees are less similar, for example with fewer random features per split. But each single tree then becomes weaker, so $\sigma^2$ or the bias can grow. The best number of features is found on validation data.

**Exercise 148.3.** Why does PCA via `np.linalg.eigh(X.T @ X)` lose accuracy compared with the SVD of $X$, and when does it matter?

*Solution.* The eigenvalues of $X^\top X$ are the squares of the singular values of $X$. Suppose the singular values are $1$ and $10^{-9}$. Their squares are $1$ and $10^{-18}$. A float64 number has about 16 digits, so next to $1$ the value $10^{-18}$ is lost in the rounding error. The SVD of $X$ works with $10^{-9}$ directly, which is still visible. This matters if you need the small directions, or if you compute in float32 with about 7 digits. For the first few directions of ordinary data, both ways are fine.

**Exercise 148.4.** Modify `gradient_boost` for binary classification with log loss.

*Solution.* Four places change. Start with the constant score that fits the share $\bar y$ of positives, $F_0=\ln(\bar y/(1-\bar y))$. In each round, compute $p=\sigma(F)$ and fit the tree to $y-p$ instead of $y-F$. The mean of $y-p$ is not the best leaf value for this loss. A Newton step is better: the sum of $y-p$ in the leaf divided by the sum of $p(1-p)$. For the prediction, apply the sigmoid to the final score.

**Exercise 148.5.** The EM log-likelihood in the laboratory increases monotonically. Construct a situation in which it diverges to infinity, and explain the role of `reg`.

*Solution.* Take two groups in one dimension. Place the mean of the first exactly on the data point $x_1$ and give it the variance $s^2$. Its density at $x_1$ is $1/(s\sqrt{2\pi})$. For $s\to0$ it grows without limit. The second group has a normal width and gives every other point a positive density. So the likelihood goes to infinity, although the model has only memorised one point. The setting `reg` adds a small number to each variance. Then $s$ cannot go to zero, and the density has an upper limit.

**Exercise 148.6.** For gradient descent on a strongly convex quadratic with eigenvalues in $[\mu,L]$, show that $\eta^\ast=2/(L+\mu)$ minimises the contraction factor and that the resulting factor is $(\kappa-1)/(\kappa+1)$.

*Solution.* Here $\mu$ is the smallest and $L$ the largest eigenvalue; the text calls the largest one $\Lambda$. Also $\kappa=L/\mu$. In each step, the error along an eigenvector is multiplied by $1-\eta\lambda$. The worst size of this factor is at one of the two ends, so it is the larger of $\lvert1-\eta\mu\rvert$ and $\lvert1-\eta L\rvert$. If $\eta$ grows from zero, the first becomes smaller at the beginning, and the second becomes larger as soon as $\eta>1/L$. The larger of the two is smallest where they are equal: $1-\eta\mu=\eta L-1$. This gives $\eta^\ast=2/(L+\mu)$. The factor is then $1-2\mu/(L+\mu)=(L-\mu)/(L+\mu)$. Divide above and below by $\mu$ to get $(\kappa-1)/(\kappa+1)$. For the eigenvalues $1$ and $10$ it is $9/11=0.82$.

**Exercise 148.7.** Derive the unclipped SMO step for the pair $(i,j)$ and show that it keeps $y^\top\alpha$ unchanged.

*Solution.* Add $y_it$ to $\alpha_i$ and subtract $y_jt$ from $\alpha_j$. The sum $\sum_ky_k\alpha_k$ changes by $y_i^2t-y_j^2t=0$. Let $d$ be the vector with $y_i$ in place $i$, $-y_j$ in place $j$ and zeros elsewhere. The dual objective is quadratic, so it becomes $D+tG^\top d+\frac12t^2d^\top Qd$. The slope is $G^\top d=y_iG_i-y_jG_j$. The curvature is $Q_{ii}+Q_{jj}-2y_iy_jQ_{ij}$. Insert $Q_{ij}=y_iy_jK_{ij}$ and use $y^2=1$: it is $K_{ii}+K_{jj}-2K_{ij}$. Setting the derivative to zero gives $t=(y_jG_j-y_iG_i)/(K_{ii}+K_{jj}-2K_{ij})$, the gain divided by the curvature.

**Exercise 148.8.** Show that the $\ell_2$-penalised softmax regression optimum satisfies $W\mathbf{1}=0$ when every column is penalised, and explain what changes if one column is fixed at zero instead.

*Solution.* Let $c$ be the average of the columns of $W$, so $c=\frac1KW\mathbf{1}$. Subtract $c$ from every column. For each example all scores then fall by the same number $x^\top c$, and softmax does not change. So the loss is the same. The penalty changes. For the columns $w_k$, $\sum_k\lVert w_k-c\rVert^2=\sum_k\lVert w_k\rVert^2-2c^\top\sum_kw_k+K\lVert c\rVert^2$. Since $\sum_kw_k=Kc$, this is $\sum_k\lVert w_k\rVert^2-K\lVert c\rVert^2$. It is smaller unless $c=0$. So at the optimum $c=0$, which means $W\mathbf{1}=0$. If instead one column is fixed at zero, the model can still express the same probabilities. But the penalty now measures all classes relative to this one class. So with a penalty the result depends on which class was chosen.

**Exercise 148.9.** Prove that in cost-complexity pruning $g(t)\ge0$ when $R$ is the weighted Gini impurity.

*Solution.* The Gini impurity $1-\sum_kp_k^2$ is a concave function of the shares, because each $-p_k^2$ bends downward. The shares in a node are the weighted average of the shares in its two children, with the weights $n_L/n$ and $n_R/n$. For a concave function, the value at an average is at least the average of the values. So the impurity of the node is at least the weighted impurity of the children. Multiply by the share of all rows in the node, $p(t)=n/N$ with $N$ rows in total: $R(t)\ge R(t_L)+R(t_R)$. Apply the same step to the children, and so on down to the leaves. This gives $R(t)\ge R(T_t)$. The denominator of $g(t)$, the number of leaves minus one, is at least one for an inner node. So $g(t)\ge0$.

**Exercise 148.10.** In histogram boosting, explain why each row is used to build at most $1+\log_2n$ histograms per tree when the smaller child is always built directly and the larger by subtraction.

*Solution.* A row is read once for the root. After that, it is read only if it goes to the smaller child, because the larger child comes from a subtraction. The smaller child has at most half the rows of its parent. So each time the row is read again, its node has at most half as many rows as the last time it was read. Starting with $n$, this can happen at most $\log_2n$ times before only one row is left. Together with the root, that is $1+\log_2n$. For a million rows it is about 21. If the tree has a limited depth, the row is also read at most $1+\mathrm{depth}$ times.

### More practice, from easy to hard

Some of these exercises follow published interview questions. The practice site PracHub lists linear regression with gradient descent for a Pinterest online assessment and for a Databricks onsite round. The page for Pinterest also gives small check numbers and follow-up questions. Exercises marked "interview" take up a question or a follow-up from there. We cannot confirm that a company really asked it in this form. The solutions are ours.

**Exercise 148.11 (easy).** A logistic model without intercept has the weight $w=0.5$. An example has $x=2$ and the label $y=0$. Compute the probability, the gradient and the new weight after a step with the learning rate $0.1$.

*Solution.* The score is $0.5\times2=1$. The probability is $\sigma(1)=0.731$. The gradient is $(p-y)x=0.731\times2=1.462$. It is positive, so a larger weight would increase the loss. The new weight is $0.5-0.1\times1.462=0.354$. The score falls to $0.708$ and the probability to $0.670$, which is closer to the label $0$.

**Exercise 148.12 (easy).** A node has 10 rows, 5 of each class. Question A gives the groups (4 of class 0, 1 of class 1) and (1, 4). Question B gives (2, 0) and (3, 5). Which one does the Gini impurity prefer?

*Solution.* For A, both groups have the shares $0.8$ and $0.2$, so the impurity is $1-0.64-0.04=0.32$. The weighted average is $0.32$. For B, the first group is pure and has $0$. The second has $1-(3/8)^2-(5/8)^2=0.469$. The weighted average is $0.8\times0.469=0.375$. The parent has $0.5$, so the gains are $0.18$ and $0.125$. The tree chooses A. A small pure group is not enough if the large group stays mixed.

**Exercise 148.13 (easy).** Two positives have the scores $0.8$ and $0.5$. Two negatives have the scores $0.5$ and $0.3$. Compute the AUC by counting pairs and with ranks.

*Solution.* The positive $0.8$ wins twice. The positive $0.5$ ties once and wins once. That is $2+0.5+1=3.5$ of 4 pairs, so $0.875$. For the ranks, $0.3$ has rank 1. The two scores $0.5$ share the ranks 2 and 3, so each gets $2.5$. The score $0.8$ has rank 4. The positives have the sum $6.5$. The formula gives $(6.5-3)/4=0.875$.

**Exercise 148.14 (easy, interview).** Implement linear regression with full-batch gradient descent and an intercept. Use the mean squared error without the factor one half, and start at zero. Return the weights, the intercept and the loss *before* each update. Check it with $x=1,2,3$, $y=3,5,7$ and the learning rate $0.1$.

*Solution.* The loss is $\frac1n\sum_i(\hat y_i-y_i)^2$. So the gradients are $\frac2nX^\top(\hat y-y)$ and $\frac2n\sum_i(\hat y_i-y_i)$. At the start all predictions are zero and the errors are $-3,-5,-7$. The first gradient is $\frac23(-3-10-21)=-22.667$, the second $\frac23(-15)=-10$. After one step, $w=2.267$ and $b=1$. Both gradients must be computed from the *old* values, before either of them is changed.

```python
def fit_linear_gd(X, y, lr, steps):
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or len(X) == 0 or y.shape != (len(X),):
        raise ValueError("X must be a non-empty table with one target per row")
    w, b, losses = np.zeros(X.shape[1]), 0.0, []
    for _ in range(steps):
        error = X @ w + b - y
        losses.append(float(np.mean(error ** 2)))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError("the loss is no longer finite: lower the learning rate")
        grad_w, grad_b = 2 * X.T @ error / len(X), 2 * error.mean()
        w, b = w - lr * grad_w, b - lr * grad_b
    return w, b, losses

line_x, line_y = [[1.0], [2.0], [3.0]], [3.0, 5.0, 7.0]
w1, b1, _ = fit_linear_gd(line_x, line_y, 0.1, 1)
w2, b2, _ = fit_linear_gd(line_x, line_y, 0.1, 2)
np.testing.assert_allclose([w1[0], b1, w2[0], b2], [2.2667, 1.0, 2.0178, 0.8933], atol=5e-5)
w_end, b_end, line_losses = fit_linear_gd(line_x, line_y, 0.1, 1000)
np.testing.assert_allclose([w_end[0], b_end], [2.0, 1.0], atol=1e-8)
assert all(later <= earlier for earlier, later in zip(line_losses, line_losses[1:]))
```

One step costs about $nd$ operations. The program refuses empty tables and wrong lengths, and it stops if the loss becomes infinite. After 1,000 steps it has found the line $y=2x+1$.

**Exercise 148.15 (medium, interview).** In the previous exercise, what happens with the learning rate $0.2$, and why? What changes with an L2 penalty and with mini-batches? When would you use the normal equations?

*Solution.* Add a column of ones. For this loss, the matrix of second derivatives is

```math
\frac2nX^\top X=\frac23\begin{pmatrix}14&6\\ 6&3\end{pmatrix}.
```

Its eigenvalues are $11.09$ and $0.240$. The learning rate must be below $2/11.09=0.180$. With $0.2$, the error in one direction is multiplied by $1-0.2\times11.09=-1.22$ in every step. It changes its sign and grows, so the loss explodes. With $0.1$, the two factors are $-0.11$ and $0.976$. This is stable, but the second direction is slow. Subtracting the mean of $x$ first separates the intercept from the slope and makes the steps much more effective.

With the penalty $\lambda\lVert w\rVert^2$, add $2\lambda w$ to the gradient of the weights, but normally not to that of the intercept. With mini-batches, compute the same mean over a few random rows. On average this is the full gradient, but it is noisy, so with a constant learning rate the weights keep moving around the solution. A direct solution is better if $d$ is small enough for about $nd^2+d^3$ operations. QR is more precise than the normal equations.

**Exercise 148.16 (medium).** Do two rounds of $k$-means with $K=2$ on the points $0,1,5,6$. Start with the centres $0$ and $1$. Give the sum of squared distances after each update.

*Solution.* In the first round, the point $0$ goes to the first centre and $1,5,6$ go to the second. The new centres are $0$ and $4$. The sum is $0+9+1+4=14$. In the second round, the point $1$ is at the distance 1 from the first centre and 3 from the second, so it changes. The groups are $0,1$ and $5,6$ with the centres $0.5$ and $5.5$. The sum is $4\times0.25=1$. In a third round nothing changes, so the algorithm stops.

**Exercise 148.17 (medium).** For one point, two groups of a mixture have the values $\ln\pi_k+\ln\mathcal N_k=-1000$ and $-1001$. Compute the responsibilities and the log-likelihood without underflow.

*Solution.* Subtract the largest value, $-1000$. The rest is $0$ and $-1$, with the exponentials $1$ and $0.3679$ and the sum $1.3679$. The responsibilities are $1/1.3679=0.731$ and $0.269$. The log-likelihood is $-1000+\ln1.3679=-999.687$. A direct computation of $e^{-1000}$ gives zero.

**Exercise 148.18 (medium).** A regression tree uses the squared error. Show how to compute the gain of a split from the sums alone. Then use the residuals $-2,-1,3$ and the split after the second row.

*Solution.* The best constant for a group with $m$ values and sum $S$ is the mean $S/m$. Multiply out the squared error:

```math
\sum_i\Big(r_i-\frac Sm\Big)^2=\sum_ir_i^2-2\frac SmS+m\frac{S^2}{m^2}=\sum_ir_i^2-\frac{S^2}m .
```

The sum of the squares is the same before and after the split, so it cancels. The gain is $S_L^2/m_L+S_R^2/m_R-S^2/m$. In the example, $S_L=-3$, $S_R=3$ and $S=0$. The gain is $9/2+9/1-0=13.5$. The squared error falls from $14$ to $0.5$. During the sweep only the running sum must be updated.

**Exercise 148.19 (medium).** Implement a decision stump, that is, a tree with one question, for labels $-1$ and $+1$ and weighted rows. Use one sorted sweep per feature. Then use it for AdaBoost (Chapter 9).

*Solution.* Start with the threshold below all values, so that every row is predicted as $+1$. The error is then the total weight of the negative rows. Now move the rows to the left side one by one; the left side is predicted as $-1$. A row with label $+1$ becomes wrong, so its weight is added. A row with label $-1$ becomes right, so its weight is subtracted. In short, add $w_iy_i$. The opposite stump has the error $1$ minus this. Only look at the error between two different values.

```python
def fit_stump(X, y, weight):
    """Labels -1 and +1, weights with sum one. Returns (error, feature, threshold, sign)."""
    start = weight[y == -1].sum()
    best = min((start, 0, -np.inf, 1), (1 - start, 0, -np.inf, -1))
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        values = X[order, j]
        errors = start + np.cumsum(weight[order] * y[order])
        for i in np.flatnonzero(values[1:] > values[:-1]):
            middle = (values[i] + values[i + 1]) / 2
            best = min(best, (errors[i], j, middle, 1), (1 - errors[i], j, middle, -1))
    return best

def stump_predict(stump, X):
    _, j, threshold, sign = stump
    return sign * np.where(X[:, j] <= threshold, -1, 1)

def fit_adaboost(X, y, rounds):
    weight, model = np.full(len(y), 1 / len(y)), []
    for _ in range(rounds):
        stump = fit_stump(X, y, weight)
        error = np.clip(stump[0], 1e-12, 1 - 1e-12)
        if error >= 0.5:
            break
        vote = 0.5 * np.log((1 - error) / error)
        weight = weight * np.exp(-vote * y * stump_predict(stump, X))
        weight = weight / weight.sum()
        model.append((vote, stump))
    return model

stump_rng = np.random.default_rng(14819)
Xb = stump_rng.normal(size=(200, 2)).round(1)              # rounding creates ties
yb = np.where(Xb[:, 0] + Xb[:, 1] > 0, 1, -1)
wb = stump_rng.random(200)
wb /= wb.sum()
slow = min(wb[s * np.where(Xb[:, j] <= t, -1, 1) != yb].sum()
           for j in range(2) for t in np.r_[-np.inf, np.unique(Xb[:, j])] for s in (1, -1))
fast = fit_stump(Xb, yb, wb)
np.testing.assert_allclose(fast[0], slow, atol=1e-12)
np.testing.assert_allclose(wb[stump_predict(fast, Xb) != yb].sum(), fast[0], atol=1e-12)
boosted = fit_adaboost(Xb, yb, 100)
score = sum(vote * stump_predict(s, Xb) for vote, s in boosted)
one_stump = float(np.mean(stump_predict(boosted[0][1], Xb) == yb))
all_stumps = float(np.mean(np.where(score > 0, 1, -1) == yb))
print("training accuracy: one stump", one_stump, " AdaBoost", all_stumps)
assert all_stumps > one_stump
```

The first check compares the sweep with a slow search over all thresholds. The data contain ties on purpose. One stump gets 78 percent of the training rows right, because it can only cut parallel to an axis. A hundred stumps together get 100 percent right.

**Exercise 148.20 (hard).** Solve the small SMO example of this chapter with $C=1$. Show that the algorithm stops after one step, and compute the intercept.

*Solution.* The gain is $2$ and the curvature $1$, so the free step would be $2$. The limit $C=1$ cuts it to $1$, and $\alpha=(1,1)$. The table $Q$ has the entries $1$ on the diagonal and $-0.5$ elsewhere, so $Q\alpha=(0.5,0.5)$ and $G=(-0.5,-0.5)$. The values $-y_iG_i$ are $0.5$ and $-0.5$. The first point has $y=1$ and $\alpha=C$, so it is not in $I_{\mathrm{up}}$, but in $I_{\mathrm{low}}$. The second has $y=-1$ and $\alpha=C$, so it is in $I_{\mathrm{up}}$ only. Therefore $m=-0.5$ and $M=0.5$, and $m-M=-1$. No allowed pair improves anything, and we stop. There is no free point, so $\rho=-(m+M)/2=0$. The scores of the two points are $0.5$ and $-0.5$. Both are classified correctly but lie inside the margin.

**Exercise 148.21 (hard).** A candidate chooses the 20 features most related to the label, using all the data, and then runs cross-validation. Show with a program that this can give a high accuracy on pure noise.

*Solution.* Create 50 rows with 2,000 random features and random labels. No method can predict new labels better than guessing. But among 2,000 random features, some match the 50 labels well by chance, also in the rows that are later used for testing. So the choice of the features has already used the test labels.

```python
def noise_accuracy(select_inside, seed):
    r = np.random.default_rng(seed)
    X, y = r.normal(size=(50, 2000)), r.permutation(np.repeat([0, 1], 25))
    def strongest(rows):
        gap = X[rows][y[rows] == 1].mean(0) - X[rows][y[rows] == 0].mean(0)
        return np.argsort(-np.abs(gap))[:20]
    everything, right = np.arange(50), 0
    for test in np.array_split(r.permutation(50), 5):
        train = np.setdiff1d(everything, test)
        chosen = strongest(train if select_inside else everything)
        centre = [X[np.ix_(train[y[train] == k], chosen)].mean(0) for k in (0, 1)]
        far = [((X[np.ix_(test, chosen)] - c) ** 2).sum(1) for c in centre]
        right += int(((far[1] < far[0]).astype(int) == y[test]).sum())
    return right / 50

outside = np.mean([noise_accuracy(False, seed) for seed in range(20)])
inside = np.mean([noise_accuracy(True, seed) for seed in range(20)])
print(f"pure noise: features chosen outside {outside:.2f}, inside the folds {inside:.2f}")
assert outside > 0.85 and inside < 0.6
```

The program classifies each test row by the nearer class mean. Over 20 repetitions, the wrong procedure reports an accuracy of 0.93. With the choice inside each fold it is 0.49, close to guessing.

**Exercise 148.22 (hard).** In histogram boosting with $\lambda=0$, a leaf contains 100 rows. The model gives each of them the probability $0.999$, and one of them has the label $0$, the others $1$. Compute the leaf value. Then change the label of one more row to $0$, and use $\lambda=1$.

*Solution.* For the 99 rows with label 1, $g=0.999-1=-0.001$. For the row with label 0, $g=0.999$. The sum is $G=-0.099+0.999=0.9$. Each $h=0.999\times0.001=0.000999$, so $H=0.0999$. The leaf value is $-0.9/0.0999=-9.01$. The old score was $\ln(0.999/0.001)=6.91$. The new one would be $-2.10$, which is a probability of $0.11$ for class 1. One wrong label among 100 has almost reversed the prediction. The parabola is a poor approximation so far away. With $\lambda=1$ the value is $-0.9/1.0999=-0.82$, a careful step. With two labels $0$, $G=-0.098+1.998=1.9$. Without a penalty the value is $-19.0$, and with $\lambda=1$ it is $-1.73$. The learning rate makes all these steps smaller still.

### Check the small calculations of this chapter

The following program repeats the hand calculations of the text and the exercises.

```python
def check_hand_numbers():
    close = lambda got, want, tol=6e-3: np.testing.assert_allclose(got, want, atol=tol)
    sig = lambda z: 1 / (1 + np.exp(-z))
    gini = lambda *c: 1 - sum((k / sum(c)) ** 2 for k in c)
    # linear regression: one step, the solution, ridge
    A, t = np.array([[0, 1], [1, 1], [2, 1.0]]), np.array([1, 3, 4.0])
    g = A.T @ (A @ np.zeros(2) - t) / 3
    close(g, [-3.67, -2.67]); close(-0.1 * g, [0.367, 0.267], 1e-3)
    half = lambda w: 0.5 * np.mean((A @ w - t) ** 2)
    close([half(np.zeros(2)), half(-0.1 * g)], [4.33, 2.52])
    close(np.linalg.solve(A.T @ A, A.T @ t), [1.5, 1.167], 1e-3)
    close(np.linalg.solve(A.T @ A + np.diag([1, 0]), A.T @ t), [1, 5 / 3], 1e-12)
    close([0.9 ** 10, 2 / 11, 1 - 2 / 11], [0.35, 0.182, 0.82]); close(1.1 ** 50, 117, 0.5)
    # logistic regression and softmax
    close([sig(2), -np.log(0.9), -np.log(0.01)], [0.88, 0.105, 4.6]); close(np.log(2), 0.6931, 1e-4)
    close(np.log1p(np.exp(-np.array([1, 5, 10]))), [0.313, 0.0067, 0.000045], 5e-4)
    w = 0.0
    for want in (0.6667, 0.6930):
        w -= (sig(w) - 2 / 3) / (sig(w) * (1 - sig(w))); close(w, want, 1e-4)
    p = np.exp([2, 1, 0]) / np.exp([2, 1, 0]).sum()
    close(p, [0.665, 0.245, 0.090], 1e-3); close(-np.log(p[1]), 1.41)
    # SMO with two points
    Q = np.array([[1, -0.5], [-0.5, 1]])
    G = Q @ np.zeros(2) - 1
    step = (-G[0] + -G[1]) / (1 + 1 - 2 * 0.5)
    close(step, 2, 1e-12); close(2 * np.array([1, 0.5]) - 2 * np.array([0.5, 1]), [1, -1], 1e-12)
    close(Q @ np.ones(2) - 1, [-0.5, -0.5], 1e-12)
    # trees, forests, boosting, pruning
    close([gini(3, 3), gini(1, 3), gini(2, 1)], [0.5, 0.375, 0.444], 1e-3)
    close([0.5 - 4 / 6 * gini(1, 3), 0.5 - gini(2, 1)], [0.25, 0.056], 1e-3)
    close([gini(4, 1), 0.8 * gini(3, 5)], [0.32, 0.375], 1e-12)
    close([0.3 + 0.7 / 10, 0.3 + 0.7 / 100], [0.37, 0.307], 1e-12)
    y, F = np.array([1, 2, 6.0]), np.array([2.25, 2.25, 4.5])
    close([((y - 3) ** 2).sum(), ((y - F) ** 2).sum()], [14, 3.88])
    close([(0.10 - 0.04) / 1, (0.50 - 0.14) / 2, 0.50 - 0.20], [0.06, 0.18, 0.30], 1e-12)
    close(np.sqrt(0.06 * 0.30), 0.134, 1e-3)
    close([1 / 1.5, 0.5 * (1 / 1.5 + 1 / 1.5)], [0.667, 0.667], 1e-3)
    for wrong, free, careful in ((1, -9.01, -0.82), (2, -19.0, -1.73)):
        G1, H1 = 100 * 0.999 - (100 - wrong), 100 * 0.999 * 0.001
        close([-G1 / H1, -G1 / (H1 + 1)], [free, careful], 0.02)
    close([np.log(999), np.log(999) - 0.9 / 0.0999, sig(np.log(999) - 0.9 / 0.0999)], [6.91, -2.10, 0.11])
    # PCA, mixtures, discriminant analysis
    P = np.array([[2, 1], [1, 2], [-2, -1], [-1, -2.0]])
    close(P.T @ P / 4, [[2.5, 2], [2, 2.5]], 1e-12)
    close(np.linalg.eigvalsh(P.T @ P / 4), [0.5, 4.5], 1e-12)
    one = np.outer(P @ np.ones(2) / 2, np.ones(2))
    close(one[0], [1.5, 1.5], 1e-12); close(((P - one) ** 2).sum(1), 0.5, 1e-12)
    dens = np.exp(-np.array([1, 9]) / 2) / np.sqrt(2 * np.pi)
    close(dens, [0.2420, 0.0044], 1e-4); close(dens[0] / dens.sum(), 0.982, 1e-3)
    close(0.75 * 1 + 0.25 * 9, 3, 1e-12); close((np.log(2 * np.pi) + 1) / 2, 1.42)
    close([8 + np.log(9), (8 + np.log(9)) / 4], [10.2, 2.55])
    close([1 / (1 + np.exp(-1)), -1000 + np.log1p(np.exp(-1))], [0.731, -999.687], 1e-3)
    # AUC, average precision, exercises
    close([(6 - 3) / 4, (6.5 - 3) / 4, (1 + 2 / 3) / 2], [0.75, 0.875, 0.833], 1e-3)
    new = 0.5 - 0.1 * 2 * sig(1)
    close([2 * sig(1), new, 2 * new, sig(2 * new)], [1.462, 0.354, 0.708, 0.670], 1e-3)
    L = np.linalg.eigvalsh(2 / 3 * np.array([[14, 6], [6, 3.0]]))
    close(L, [0.240, 11.09]); close([2 / L[1], 1 - 0.2 * L[1]], [0.180, -1.22])
    close(1 - 0.1 * L, [0.976, -0.11])
    close([500 * 2000 * 32 * 8 / 1e6, 256 * 2000 * 8 / 1e6, 500 * 501 / 2], [256, 4.1, 125250], 0.01)
    print("all small calculations confirmed")

check_hand_numbers()
```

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
