# Linear models, regularization, and model selection

Suppose you want to predict delivery time from distance. A first model assigns a starting time and adds a fixed number of minutes per kilometre. If the data also include travel time estimated by another service, using both features may improve predictions. It may also make the individual weights hard to interpret if the two measurements almost always move together. Linear regression is small enough to show exactly where this difficulty comes from.

## Linear regression

### The model and the normal equations

Let $N$ be the number of examples and $d$ the number of features. Store the feature values for example $i$ in the column vector $x_i$, its observed response in $y_i$, and its prediction in $\hat y_i=w^\top x_i+b$. Here $w$ contains the feature weights and $b$ is a constant offset. Adding a feature equal to one for every example lets us include the offset as one extra entry of $w$. With that convention, $X$ is the matrix whose row $i$ is $x_i^\top$. The prediction column is $Xw$ and the residual column is $r=y-Xw$.

Least squares minimizes $L(w)=\frac12\lVert r\rVert_2^2$. The factor of one half simplifies the derivative and leaves the minimizers unchanged. To see the condition at a solution, perturb $w$ by a column $v$. The new residual is $r-Xv$, so

```math
L(w+v)-L(w)=-r^\top Xv+\tfrac12\lVert Xv\rVert_2^2.
```

The first term is linear in $v$, giving gradient $-X^\top r$. At a minimum this must be zero. Conversely, if it is zero, the only term left in the change is a nonnegative square, so $w$ is a global minimum. Written out, the condition is $X^\top Xw=X^\top y$. It also says the residual has zero dot product with every feature column.

If the columns are independent, $X^\top X$ is invertible because its quadratic form at any nonzero vector $v$ is $\lVert Xv\rVert_2^2>0$. This gives the symbolic solution $w=(X^\top X)^{-1}X^\top y$. In computation, QR or the singular value decomposition usually gives a more reliable answer than forming the inverse. In particular, forming $X^\top X$ squares the positive singular values of $X$. It squares their ratio as well, exaggerating the difference between strongly and weakly determined directions.

If two columns are identical, increasing one weight and decreasing the other by the same amount leaves every prediction unchanged. For example, with $`X=\begin{bmatrix}1&1\cr 2&2\end{bmatrix}`$ and $y=(3,6)^\top$, every pair with $w_1+w_2=3$ fits exactly. The minimum-length pair is $(1.5,1.5)^\top$: writing the pairs as $(1.5+t,1.5-t)$ gives squared length $4.5+2t^2$. More generally a singular value decomposition computes the minimum-norm solution by retaining only directions with nonzero singular values.

### The probabilistic view

Treat the inputs as fixed. For row $i$, suppose the observed response is $y_i=w^\top x_i+\epsilon_i$, where the errors $\epsilon_i$ are independent Gaussians with mean zero and the same variance $\sigma^2>0$. The constant feature, if present, represents the intercept. The Gaussian density for row $i$ is $(2\pi\sigma^2)^{-1/2}\exp(-(y_i-w^\top x_i)^2/(2\sigma^2))$. Independence lets us multiply these densities to get the likelihood of all the responses. Taking the negative logarithm turns the product into a sum:

```math
-\log p(y\mid X,w,\sigma^2)=\frac{1}{2\sigma^2}\sum_{i=1}^{N}(y_i-w^\top x_i)^2+\frac N2\log(2\pi\sigma^2).
```

For fixed variance, only the sum of squares depends on $w$. Thus least squares also maximizes the Gaussian likelihood. To fit the variance, write $v=\sigma^2$ and let $A=\sum_i(y_i-w^\top x_i)^2$. The derivative with respect to $v$ is $-A/(2v^2)+N/(2v)$, which vanishes at $v=A/N$. If $A=0$, the likelihood grows without bound as $v$ approaches zero from above. This is the maximum-likelihood variance calculation. For unbiased variance estimation in a correctly specified linear model, account for the degrees of freedom spent fitting the coefficients, as the sampling section below explains.

The loss changes when the noise model changes. A Laplace error with positive scale $s$ has a density proportional to $\exp(-|\epsilon_i|/s)$, so the negative log-likelihood uses absolute deviations. Its best constant prediction is a median. If the prediction is above the median, lowering it shortens the distances to more than half of the responses. The analogous argument applies below the median.

Sometimes the uncertainty varies with the input. For example, delivery-time errors may be larger on long routes. A Gaussian model can predict a mean $\mu(x)$ and a positive variance $v(x)$ for each input. A common parameterization predicts $a(x)=\log v(x)$ and sets $v(x)=e^{a(x)}$. The negative log-likelihood for one row, apart from a constant, is $\tfrac12[a(x)+e^{-a(x)}(y-\mu(x))^2]$. Making the variance bigger reduces the squared-error term and increases the log-variance term. For a fixed mean and one nonzero squared residual $r^2$, the derivative with respect to $a$ is $\tfrac12(1-r^2e^{-a})$, so the minimum is at $v=r^2$. If the model can exactly fit both the mean and variance of individual training rows, the zero-residual case can drive fitted variances toward zero. Share parameters across rows, constrain the variance, and check uncertainty on held-out data.

### Assumptions, and which ones matter for what

Least squares can always minimize the training sum of squared residuals. The assumptions determine what the resulting fit means.

- **Estimating a coefficient.** Assume the conditional mean really has the form $Xw^\ast$ and that the design has full column rank. Then the fitted vector is $w^\ast+(X^\top X)^{-1}X^\top\epsilon$. If $\mathbb E[\epsilon\mid X]=0$, averaging this expression over the errors leaves $w^\ast$. That is the sense in which least squares is unbiased.
- **Quantifying uncertainty.** The textbook covariance calculation uses independent or uncorrelated errors with common variance. When variance depends on the input, the coefficient calculation is still unbiased under the preceding mean assumption. Its textbook covariance need not be correct. Use an uncertainty estimate appropriate for the variation and the dependence in the data. Gaussian errors supply the exact finite-sample distributions used by the textbook $t$ and $F$ tests.
- **Predicting under squared loss.** Even when the true conditional mean is nonlinear, there can be a best approximation within the linear model class. Its coefficients describe an approximation under the population being predicted. Estimating it from a training sample and using it after deployment are separate questions about generalization and how the population was sampled.

A regression coefficient is a description of a conditional relationship under the model. Interpreting it as the effect of changing a feature requires a causal design or additional assumptions.

### Closed form versus gradient descent

Solving the normal equations by Cholesky costs $O(Nd^2+d^3)$: forming $X^\top X$ costs $Nd^2$, and factoring it $d^3/3$. QR costs $O(Nd^2)$ with better stability. Gradient descent costs $O(Nd)$ per iteration. To reach accuracy $\epsilon$ it needs about $\kappa\log(1/\epsilon)$ iterations, where the **condition number** $\kappa$ is the ratio of the largest to the smallest eigenvalue of $X^\top X$. A large $\kappa$ means the loss is a long, narrow valley, as the feature-scaling example below shows; stochastic gradient descent processes data in a stream. For moderate $d$, direct methods win; for huge $N$ or $d$, sparse data, or online settings, iterative methods (conjugate gradient, LSQR, SGD) are preferred.

### Feature scaling

To see how scale enters optimization, imagine two centered feature columns that are orthogonal. Their squared lengths are 1 and $10^{12}$. The Hessian $X^\top X$ is diagonal because their dot product is zero. Its eigenvalues are the squared lengths, so their ratio is $10^{12}$. A step small enough to handle the steep direction makes almost no progress along the flat one. This example separates the effect of units from correlation. If the columns are highly correlated, rescaling them to the same length can still leave a poorly determined direction.

Standardization subtracts each feature's training mean and divides by its training standard deviation. For nonconstant features it gives the centered columns equal squared lengths. Unpenalized least squares with an intercept represents the same predictions before and after this change: if a feature $x_j$ becomes $(x_j-\mu_j)/s_j$, replacing its coefficient $w_j$ by $s_jw_j$ contributes $w_jx_j-w_j\mu_j$. Add the removed constants to the intercept. With regularization the problem changes because the penalty now sees coefficients in the new units. Save the means and scales computed on the training data and reuse them for validation and deployment. Computing them again using the validation set lets those observations influence the fitted transformations.

**Practice.** Two centered features are identical and the true fitted coefficient sum is $c$. Among all splits $w_1+w_2=c$, what split does an $\ell_2$ penalty prefer? What does an $\ell_1$ penalty do when $c>0$?

**Solution.** Write $w_1=c/2+t$ and $w_2=c/2-t$. Then $w_1^2+w_2^2=c^2/2+2t^2$, which is smallest at $t=0$. The $\ell_1$ penalty obeys $|w_1|+|w_2|\ge|w_1+w_2|=c$, with equality for every split with both coefficients nonnegative. It does not choose uniquely among those splits. A solver may return a solution with just one nonzero entry, but another split can attain the same penalized objective.

### Basis functions and polynomial regression

A model linear in its parameters can be nonlinear in its inputs. Replacing $x$ by features $\phi(x)=(1,x,x^2,\ldots,x^k)$ gives polynomial regression, still solved by least squares. With $N$ distinct scalar inputs, a polynomial of degree at most $N-1$ can interpolate any $N$ targets. Increasing the degree can produce oscillations between observed points, particularly near the ends of the interval. This is the setting behind Runge's phenomenon. The raw powers can also become highly correlated or have very different magnitudes, making the coefficient calculation sensitive to rounding. Splines, radial basis functions, and random Fourier features are better-behaved bases, and kernel methods (Chapter 8) use infinitely many basis functions implicitly.

## Ridge regression

### Why penalize the weights

Least squares has two weaknesses that the previous section exposed. When two features carry nearly the same information, many weight vectors fit almost equally well, and the solution can swing to large positive and negative values that cancel each other. When there are more features than examples, $X^\top X$ is not invertible and least squares has infinitely many solutions. In both cases the data do not pin down the weights. **Regularization** adds a preference that breaks the tie: among weight vectors that fit similarly well, prefer small ones.

### Definition and closed form

**Ridge regression** adds the squared length of the weight vector to the least-squares loss. With penalty strength $\lambda\ge0$,

```math
L(w)=\tfrac12\lVert Xw-y\rVert^2+\tfrac\lambda2\lVert w\rVert^2.
```

The penalty $\lVert w\rVert^2=\sum_jw_j^2$ is called the $\ell_2$ penalty, because $\lVert w\rVert$ is the $\ell_2$ (Euclidean) length. To find the minimizer, take the gradient and set it to zero. The gradient of the first term is $X^\top(Xw-y)$, as in least squares, and the gradient of $\frac\lambda2\lVert w\rVert^2$ is $\lambda w$. So

```math
X^\top(Xw-y)+\lambda w=0\quad\Longrightarrow\quad(X^\top X+\lambda I)\thinspace w=X^\top y\quad\Longrightarrow\quad w_\lambda=(X^\top X+\lambda I)^{-1}X^\top y.
```

The matrix $X^\top X+\lambda I$ is always invertible when $\lambda>0$. For any nonzero vector $v$, its quadratic form is $v^\top(X^\top X+\lambda I)v=\lVert Xv\rVert^2+\lambda\lVert v\rVert^2\ge\lambda\lVert v\rVert^2>0$. The objective is then strictly convex and has exactly one minimizer, even when there are more features than examples.

**A one-feature example.** Take inputs $x=(1,2,3)$, targets $y=(1,3,2)$ and no intercept. Then $X^\top X=\sum_ix_i^2=14$ and $X^\top y=\sum_ix_iy_i=13$. Least squares gives $w=13/14\approx0.929$. Ridge gives $w_\lambda=13/(14+\lambda)$: $0.867$ for $\lambda=1$, and $0.464$ for $\lambda=14$. With one feature, ridge simply divides by a larger number. When $\lambda$ equals $\sum_ix_i^2$, the estimate is halved.

**Duplicate features.** The least-squares section used $`X=\begin{bmatrix}1&1\cr 2&2\end{bmatrix}`$ and $y=(3,6)^\top$. There, every pair with $w_1+w_2=3$ fits exactly. Ridge picks one answer. Here $`X^\top X=\begin{bmatrix}5&5\cr 5&5\end{bmatrix}`$ and $X^\top y=(15,15)^\top$. The system is symmetric in the two weights, so its unique solution has $w_1=w_2=a$ with $(10+\lambda)a=15$. With $\lambda=1$, each weight is $15/11\approx1.364$, and their sum is $2.727$, slightly less than 3. As $\lambda$ shrinks toward zero, the weights approach $(1.5,1.5)$, the minimum-length exact fit. Ridge shares weight equally between identical features.

### Where the penalty comes from: a Gaussian prior

The penalty can be derived instead of assumed. Keep the probabilistic model of least squares: $y_i=w^\top x_i+\epsilon_i$ with independent Gaussian errors of variance $\sigma^2$. Now also treat the weights as random, with a **prior distribution** that says, before seeing data, that each weight is probably near zero. Take each $w_j$ to be Gaussian with mean zero and variance $\tau^2$, independently. Bayes' rule gives the **posterior**, the distribution of $w$ after seeing the data:

```math
p(w\mid X,y)\propto p(y\mid X,w)\thinspace p(w).
```

The most probable weight vector under the posterior is the **maximum a posteriori** (MAP) estimate. Maximizing the posterior is the same as minimizing its negative logarithm. Up to constants that do not depend on $w$,

```math
-\log p(w\mid X,y)=\frac{1}{2\sigma^2}\lVert y-Xw\rVert^2+\frac{1}{2\tau^2}\lVert w\rVert^2.
```

Multiplying by $\sigma^2$ does not change the minimizer and gives the ridge objective with $\lambda=\sigma^2/\tau^2$. The penalty is strong when the noise is large compared with the prior spread. With $\sigma=1$ and $\tau=0.5$, for example, $\lambda=4$. Because both the likelihood and the prior are Gaussian, the posterior is Gaussian too, so its most probable point is also its mean.

### What ridge does in each direction

The singular value decomposition shows exactly how ridge changes the fit. Every matrix can be written as $X=U\Sigma V^\top$. The columns $v_i$ of $V$ are orthonormal input directions, the columns $u_i$ of $U$ are orthonormal output directions, and the nonnegative numbers $\sigma_i$ on the diagonal of $\Sigma$, the **singular values**, say how strongly $X$ stretches each input direction: $Xv_i=\sigma_iu_i$. It follows that $X^\top u_i=\sigma_iv_i$ and $X^\top Xv_i=\sigma_i^2v_i$. A small $\sigma_i$ means the data barely vary along $v_i$, so the weight in that direction is poorly determined.

Take the dot product of the ridge equation $(X^\top X+\lambda I)w=X^\top y$ with $v_i$. On the left, $v_i^\top X^\top Xw=\sigma_i^2v_i^\top w$ and $v_i^\top\lambda w=\lambda v_i^\top w$. On the right, $v_i^\top X^\top y=\sigma_iu_i^\top y$. So $(\sigma_i^2+\lambda)\thinspace v_i^\top w=\sigma_iu_i^\top y$. If $\sigma_i=0$, the right side is zero, and $v_i^\top w=0$ when $\lambda>0$. Collecting the components,

```math
w_\lambda=\sum_{\sigma_i>0}\frac{\sigma_i}{\sigma_i^2+\lambda}(u_i^\top y)\thinspace v_i,
\qquad
Xw_\lambda=\sum_{\sigma_i>0}\frac{\sigma_i^2}{\sigma_i^2+\lambda}(u_i^\top y)\thinspace u_i.
```

The second formula multiplies each weight direction by $X$, which contributes another factor $\sigma_i$. Compare it with least squares, which is the case $\lambda=0$: each fitted component $(u_i^\top y)u_i$ is now multiplied by the **shrinkage factor** $\sigma_i^2/(\sigma_i^2+\lambda)$. A well-determined direction, with $\sigma_i^2\gg\lambda$, keeps almost all of its least-squares fit. A poorly determined one, with $\sigma_i^2\ll\lambda$, is strongly damped. Ridge does not shrink all weights equally. It shrinks most where the data say least.

The map from observed responses $y$ to fitted responses $Xw_\lambda$ is a matrix with eigenvalues $\sigma_i^2/(\sigma_i^2+\lambda)$ in the output directions $u_i$, and zero elsewhere. The sum of these eigenvalues is called the **effective degrees of freedom**. It equals the number of independent features, $\mathrm{rank}(X)$, when $\lambda=0$, and falls toward zero as $\lambda$ grows. It measures how many parameters the fit effectively uses.

### Bias and variance of ridge

Fix the design matrix $X$. Assume $y=Xw^\ast+\epsilon$, where the noise has mean zero and covariance $\sigma^2I$ given $X$. To avoid a clash with the noise level $\sigma$, write $s_i$ for the singular values in this subsection. If $s_i>0$, set $u_i=Xv_i/s_i$. Projecting the ridge equation onto $v_i$ as before, and substituting $y=Xw^\ast+\epsilon$, gives the component of the estimate along $v_i$:

```math
v_i^\top\hat w_\lambda=\frac{s_i^2}{s_i^2+\lambda}\thinspace v_i^\top w^\ast+\frac{s_i}{s_i^2+\lambda}\thinspace u_i^\top\epsilon.
```

The noise term has mean zero and variance $\sigma^2s_i^2/(s_i^2+\lambda)^2$. The mean of the estimate is the first term, so the **bias**, the mean minus the truth, is $-\lambda\thinspace v_i^\top w^\ast/(s_i^2+\lambda)$. Increasing $\lambda$ raises the bias and lowers the variance. If $s_i=0$ and $\lambda>0$, the estimator sets that component to zero. The data contain no information about it, so the bias is the negative of the true component.

**Why a little shrinkage always helps the parameter error.** Assume full column rank and $\sigma^2>0$, and put $w_i^\ast=v_i^\top w^\ast$. The mean squared error in direction $i$ is the squared bias plus the variance:

```math
\frac{\lambda^2(w_i^\ast)^2}{(s_i^2+\lambda)^2}+\frac{\sigma^2s_i^2}{(s_i^2+\lambda)^2}.
```

At $\lambda=0$, the derivative of the first term is zero, because its numerator is proportional to $\lambda^2$. The derivative of the second term is $-2\sigma^2/s_i^4<0$. The total therefore decreases for small enough positive $\lambda$. Some amount of ridge penalty beats least squares in expected parameter error, whatever the true weights are. This is a statement about this fixed-design setting. The best $\lambda$ for prediction is chosen on validation data.

### Practical details

**The intercept is usually not penalized.** If the intercept is unpenalized, adding a constant to every target is absorbed by the intercept, and nothing else changes. Penalizing it breaks this equivalence. For fixed slopes $w$, setting the derivative with respect to the intercept to zero says the residuals sum to zero, so the optimal intercept is $\bar y-\bar x^\top w$, where $\bar y$ and $\bar x$ are the training means. Substituting it leaves centred targets and centred features. In practice, centre the data, fit the slopes, then recover the intercept from that formula.

**Feature scale matters.** The penalty treats all weights alike, so a feature measured in millimetres, whose weight is a thousand times smaller than in metres, is penalized far less. Standardize features before fitting ridge, using means and scales computed on the training data only, unless a different penalty per feature is intended.

**Early stopping acts like ridge.** Gradient descent on least squares, started from $w=0$ with step size $\eta$ and stopped after $t$ steps, recovers the fraction $1-(1-\eta\sigma_i^2)^t$ of the least-squares component along each $v_i$. This is close to 1 for large $\sigma_i$ and close to $t\eta\sigma_i^2$ for small $\sigma_i$. The pattern resembles the ridge factor $\sigma_i^2/(\sigma_i^2+\lambda)$ with $\lambda\approx1/(\eta t)$. Training for fewer steps is like a stronger penalty.

## Lasso and sparsity

### The objective

The **lasso** (Tibshirani, 1996) replaces the squared length by the sum of absolute values, the $\ell_1$ norm $\lVert w\rVert_1=\sum_j\lvert w_j\rvert$:

```math
L(w)=\tfrac12\lVert Xw-y\rVert^2+\lambda\lVert w\rVert_1.
```

The change looks small, but its effect is qualitative. For large enough $\lambda$, many lasso coefficients are *exactly* zero, so the lasso selects features and estimates their weights at the same time. Ridge coefficients become small but essentially never exactly zero. The rest of this section explains why.

The lasso also has a Bayesian reading. Replace the Gaussian prior by a **Laplace prior**, $p(w_j)\propto\exp(-\lvert w_j\rvert/b)$, which has a sharp peak at zero. Its negative logarithm is $\lvert w_j\rvert/b$, and the MAP estimate is the lasso with $\lambda=\sigma^2/b$.

### Why the $\ell_1$ penalty produces exact zeros: one coordinate

Start with the simplest case, where the problem separates into one coordinate at a time. If the feature columns are orthonormal, $X^\top X=I$, the loss becomes $\frac12\lVert w-z\rVert^2$ plus a constant, where $z=X^\top y$ is the least-squares solution. Each coordinate then solves its own problem,

```math
\min_w\ \tfrac12(w-z)^2+\lambda\lvert w\rvert.
```

The absolute value has a corner at $w=0$, where it has no derivative, so treat three cases.

*If* $`w>0`$, the objective is $\frac12(w-z)^2+\lambda w$, with derivative $w-z+\lambda$. It vanishes at $w=z-\lambda$, which is consistent with $w>0$ only if $z>\lambda$.

*If* $`w<0`$, the derivative is $w-z-\lambda$, which vanishes at $w=z+\lambda$, consistent only if $z<-\lambda$.

*If* $`\lvert z\rvert\le\lambda`$, neither case gives a valid point, so the minimum is at the corner, $w=0$. To confirm this, compare $w=0$ with any $w\ne0$. The objective changes by $\frac12w^2-wz+\lambda\lvert w\rvert\ge\frac12w^2+\lvert w\rvert(\lambda-\lvert z\rvert)>0$, using $wz\le\lvert w\rvert\lvert z\rvert$.

Together, these cases give the **soft-thresholding** operator:

```math
S(z,\lambda)=\mathrm{sign}(z)\max(\lvert z\rvert-\lambda,0).
```

It moves $z$ toward zero by $\lambda$ and stops at zero. With $\lambda=0.5$, the values $z=0.9$, $0.3$ and $-1.2$ become $0.4$, $0$ and $-0.7$. Ridge in the same setting gives $z/(1+\lambda)$, so the same values become $0.6$, $0.2$ and $-0.8$. Ridge shrinks every coefficient in proportion and never reaches zero.

The reason is visible in the derivatives. Near zero, the ridge penalty $\frac\lambda2w^2$ has slope $\lambda w$, which vanishes as $w$ shrinks. Its push toward zero fades exactly when the coefficient gets small. The $\ell_1$ penalty has slope $\pm\lambda$ however small $w$ is. It keeps pushing with constant force, and if the data's pull, $\lvert z\rvert$, is weaker than $\lambda$, the coefficient is held at zero.

### The general optimality condition: subgradients

Without an orthonormal design, the coordinates interact, and we need a way to state optimality at points where $\lvert w_j\rvert$ has a corner. For a convex function $f$, a number $g$ is a **subgradient** of $f$ at $w$ if the line through $(w,f(w))$ with slope $g$ lies below the graph everywhere: $f(v)\ge f(w)+g(v-w)$ for all $v$. Where $f$ is differentiable, the only subgradient is the derivative. At the corner of $\lvert w\rvert$, every slope between $-1$ and $1$ works, so the set of subgradients, the **subdifferential**, is the interval $[-1,1]$. A convex function is minimized exactly where zero is one of its subgradients.

Apply this to the lasso. The subgradient condition for coordinate $j$ reads $x_j^\top(y-Xw)=\lambda g_j$, where $g_j=\mathrm{sign}(w_j)$ if $w_j\ne0$ and $g_j\in[-1,1]$ if $w_j=0$. In words:

```math
x_j^\top(y-Xw)=\lambda\thinspace\mathrm{sign}(w_j)\ \text{ if }w_j\ne0,\qquad\left\lvert x_j^\top(y-Xw)\right\rvert\le\lambda\ \text{ if }w_j=0.
```

The quantity $x_j^\top(y-Xw)$ is the correlation between feature $j$ and the current residual. An active feature has correlation exactly $\pm\lambda$. An excluded feature has correlation no larger than $\lambda$ in absolute value, so it is not useful enough to pay the penalty.

At $w=0$, the residual is $y$. So $w=0$ is optimal exactly when $\lvert x_j^\top y\rvert\le\lambda$ for every $j$. The smallest penalty that sets every coefficient to zero is therefore

```math
\lambda_{\max}=\max_j\lvert x_j^\top y\rvert,
```

and a regularization path is usually computed for a decreasing sequence of $\lambda$ values starting there.

### The geometric picture

The penalized problem is equivalent to a constrained one: minimize the squared error subject to $\lVert w\rVert_1\le t$, for a budget $t$ that corresponds to $\lambda$. In two dimensions the set $\lvert w_1\rvert+\lvert w_2\rvert\le t$ is a diamond with corners on the axes. The contours of the squared error are ellipses centred at the least-squares solution. As they grow, they typically first touch the diamond at a corner, where one coordinate is zero. The ridge constraint $w_1^2+w_2^2\le t^2$ is a disc with no corners, so the first contact is generically at a point where both coordinates are nonzero.

A two-coordinate example makes this concrete. With an orthonormal design and least-squares solution $z=(2,0.5)$, the lasso with $\lambda=1$ gives $(S(2,1),S(0.5,1))=(1,0)$, a sparse answer. Ridge with $\lambda=1$ gives $(2,0.5)/2=(1,0.25)$.

### Fitting the lasso: coordinate descent

The lasso has no closed form in general, but each coordinate has one. Fix all weights except $w_j$, and let $r^{(j)}=y-\sum_{k\ne j}x_kw_k$ be the **partial residual**, what remains to be explained after the other features. The objective as a function of $w_j$ alone is

```math
\tfrac12\lVert r^{(j)}-x_jw_j\rVert^2+\lambda\lvert w_j\rvert+\text{const}=\tfrac12\lVert x_j\rVert^2w_j^2-w_j\thinspace x_j^\top r^{(j)}+\lambda\lvert w_j\rvert+\text{const}.
```

Divide by $\lVert x_j\rVert^2$ and complete the square. This is the one-coordinate problem with $z=x_j^\top r^{(j)}/\lVert x_j\rVert^2$ and threshold $\lambda/\lVert x_j\rVert^2$, so its solution is

```math
w_j\leftarrow\frac{S\left(x_j^\top r^{(j)},\thinspace\lambda\right)}{\lVert x_j\rVert^2}.
```

**Coordinate descent** cycles through the coordinates, applying this update, until nothing changes. Because the objective is convex and the nonsmooth part separates across coordinates, this converges to a minimizer. It is the algorithm used by glmnet and scikit-learn. Fitting a decreasing sequence of $\lambda$ values from $\lambda_{\max}$, starting each fit from the previous solution (a **warm start**), traces the whole regularization path cheaply. Alternatives are proximal gradient methods (ISTA and its accelerated version FISTA), which take a gradient step on the squared error and then soft-threshold, and LARS, which follows the piecewise-linear path of solutions exactly.

### Properties and limitations

The lasso's coefficients are biased toward zero, since every active coefficient is pulled in by $\lambda$. Refitting ordinary least squares on the selected features, the **relaxed lasso**, removes much of that bias.

Correlated features cause instability. If two features are nearly identical, the lasso tends to pick one and drop the other, and a slightly different sample may make it pick the other one. With exact duplicates the solution is not unique: the penalty $\lvert w_1\rvert+\lvert w_2\rvert$ is the same for every split of a fixed sum with equal signs. Whether the lasso selects exactly the truly relevant features depends on the design. The **irrepresentable condition** (Zhao and Yu, 2006) makes this precise. Roughly, no irrelevant feature may be too well explained by a linear combination of the relevant ones. When an irrelevant feature is strongly correlated with the relevant set, it can enter the model in their place.

### Elastic net

The **elastic net** (Zou and Hastie, 2005) combines both penalties. With a mixing weight $\alpha\in[0,1]$,

```math
\lambda\left(\alpha\lVert w\rVert_1+\tfrac{1-\alpha}{2}\lVert w\rVert^2\right).
```

The $\ell_1$ part keeps sparsity. The $\ell_2$ part makes the objective strictly convex, so the solution is unique, and it makes correlated features share weight. For two identical features, the lasso penalty is the same for every split of their combined coefficient. The added term $\frac{\lambda(1-\alpha)}{2}(w_1^2+w_2^2)$ is smallest for an equal split, as the ridge example above showed, so the elastic net gives them equal weights. This is the **grouping effect**. More generally, Zou and Hastie showed that for standardized features with correlation $\rho$, the coefficients of two selected features differ by at most a quantity proportional to $\sqrt{2(1-\rho)}$, so highly correlated features receive nearly equal coefficients.

The coordinate update changes in one place. For standardized features (mean 0 and $\frac1n\sum_ix_{ij}^2=1$) and the objective $\frac1{2n}\lVert y-Xw\rVert^2+\lambda\left(\alpha\lVert w\rVert_1+\frac{1-\alpha}2\lVert w\rVert^2\right)$, the same derivation gives

```math
w_j\leftarrow\frac{S\left(\tfrac1nx_j^\top r^{(j)},\ \lambda\alpha\right)}{1+\lambda(1-\alpha)}.
```

Soft-thresholding creates the zeros, and the denominator shrinks the survivors as ridge does.

**Which to choose.** Use ridge when many features each contribute a little and stable predictions matter. Use the lasso when you expect only a few features to matter and they are not strongly correlated. Use the elastic net when you want sparsity but features come in correlated groups, as with genes or related n-grams in text. In every case choose $\lambda$, and $\alpha$ for the elastic net, by cross-validation.

### Practice

**Question (fundamentals).** Why does the lasso give exact zeros while ridge does not?

*Answer.* Near zero, the ridge penalty's slope $\lambda w$ vanishes, so its pull toward zero fades. The $\ell_1$ penalty's slope stays $\pm\lambda$. If the data's correlation with the residual is below $\lambda$ in absolute value, the coefficient stays at zero. Geometrically, the $\ell_1$ ball has corners on the axes, and the loss contours tend to touch it there.

**Question (calculation).** With an orthonormal design, the least-squares coefficients are $(3,-0.4,1.1)$. What are the lasso coefficients with $\lambda=1$, and the ridge coefficients with $\lambda=1$?

*Answer.* Lasso: $(2,0,0.1)$. Ridge: $(1.5,-0.2,0.55)$.

**Question (derivation).** Show that ridge regression is the MAP estimate under a Gaussian prior and find $\lambda$.

*Answer.* The negative log posterior is $\frac{1}{2\sigma^2}\lVert y-Xw\rVert^2+\frac{1}{2\tau^2}\lVert w\rVert^2$ plus constants. Multiplying by $\sigma^2$ gives the ridge objective with $\lambda=\sigma^2/\tau^2$.

**Question (debugging).** Your lasso keeps choosing a different one of two correlated features on each bootstrap sample. Is the model broken?

*Answer.* No. That is expected lasso behaviour with correlated features, and predictions may still be stable. If stable selection matters, use the elastic net, or report the group of features together.

```python
# Checks for the ridge and lasso sections.
import numpy as np
x, y = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 2.0])
print("one-feature ridge for lambda = 0, 1, 14:", [round(x @ y / (x @ x + lam), 3) for lam in (0, 1, 14)])
X2, y2 = np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([3.0, 6.0])
print("duplicate features, ridge lambda = 1:", np.linalg.solve(X2.T @ X2 + np.eye(2), X2.T @ y2).round(4))
S = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0)
print("soft thresholding:", S(np.array([0.9, 0.3, -1.2]), 0.5), " practice:", S(np.array([3.0, -0.4, 1.1]), 1.0), np.array([3.0, -0.4, 1.1]) / 2)
rng = np.random.default_rng(0)
A = rng.normal(size=(30, 5)); b = A @ np.array([3.0, 0, 0, -2.0, 0]) + 0.5 * rng.normal(size=30); lam = 10.0
w = np.zeros(5)
for _ in range(500):                                                    # coordinate descent
    for j in range(5):
        r = b - A @ w + A[:, j] * w[j]; w[j] = S(A[:, j] @ r, lam) / (A[:, j] @ A[:, j])
v, Lip = np.zeros(5), np.linalg.eigvalsh(A.T @ A).max()
for _ in range(20000): v = S(v - A.T @ (A @ v - b) / Lip, lam / Lip)    # proximal gradient (ISTA), an independent solver
g = A.T @ (b - A @ w)
print("coordinate descent", w.round(4), "| ISTA", v.round(4))
print("optimality: active correlations equal lambda * sign:", np.allclose(g[w != 0], lam * np.sign(w[w != 0])),
      "| inactive within [-lambda, lambda]:", bool(np.all(np.abs(g[w == 0]) <= lam)), "| lambda_max", np.abs(A.T @ b).max().round(2))
```

## Logistic regression

### From log-odds to the sigmoid

For binary $y\in\lbrace0,1\rbrace$, model the log-odds as linear:

```math
\log\frac{p(y=1\mid x)}{1-p(y=1\mid x)}=w^\top x+b=z.
```

Solving for $p$: $\frac{p}{1-p}=e^z$, so $p=e^z(1-p)$, $p(1+e^z)=e^z$, and

```math
p(y=1\mid x)=\frac{e^z}{1+e^z}=\frac{1}{1+e^{-z}}=\sigma(z).
```

The decision boundary $p=\frac12$ is the hyperplane $w^\top x+b=0$; the classifier is linear, and the sigmoid converts the decision score $z$ into a probability. The geometric signed distance from the boundary is $z/\Vert w\Vert$ when $w\ne0$. Increasing feature $x_j$ by one unit adds $w_j$ to the log-odds, multiplying the odds by $e^{w_j}$. It does not multiply the probability by a constant: near $p=0.5$ the probability changes by about $w_j/4$ (the slope of the sigmoid at zero is $\frac14$), and near $p=0$ or $1$ it barely changes.

### Likelihood and gradient

Write $z_i=w^\top x_i+b$ for the decision score of row $i$ and $p_i=\sigma(z_i)$ for its predicted probability. Conditional on the inputs, assume the labels are independent Bernoulli draws. The probability of observing the label $y_i$ is $p_i$ when $y_i=1$ and $1-p_i$ when $y_i=0$. Using the exponent $y_i$ selects the correct term, so the likelihood is $\prod_i p_i^{y_i}(1-p_i)^{1-y_i}$. Its negative logarithm is the sum of the binary cross-entropies $\ell_i=-y_i\log p_i-(1-y_i)\log(1-p_i)$.

Since $\log p_i=z_i-\log(1+e^{z_i})$ and $\log(1-p_i)=-\log(1+e^{z_i})$, the same loss can be written using only the score:

```math
\ell_i=\log(1+e^{z_i})-y_iz_i .
```

Differentiating gives $e^{z_i}/(1+e^{z_i})-y_i=p_i-y_i$. Changing $w$ changes the score at rate $x_i$, and changing $b$ changes it at rate one. If $L$ is the **mean** of the row losses, then

```math
\nabla_w L=\frac1N X^\top(p-y), \qquad
\frac{\partial L}{\partial b}=\frac1N\sum_{i=1}^{N}(p_i-y_i).
```

Here $X$ contains only the input features. If the design instead includes a column of ones, its gradient entry gives the intercept derivative. The next section uses that augmented design and the **summed** loss, so its gradients and Hessian omit the factor $1/N$.

**Compute the loss from the score.** A model can return a probability that rounds to exactly one. Taking the logarithm of its complement then fails even when the score and actual loss are finite. The equivalent expression $\max(z_i,0)-y_i z_i+\log(1+e^{-|z_i|})$ only exponentiates a nonpositive number. For $z_i=1000$ and $y_i=0$, the probability rounds to one but the loss is about 1000. For the same score and $y_i=1$, the loss is near zero.

### Convexity and Newton's method

Differentiating the gradient again, $\partial p_i/\partial w=p_i(1-p_i)x_i$, so

```math
\nabla^2L=\sum_ip_i(1-p_i)\thinspace x_ix_i^\top=X^\top SX,\qquad S=\mathrm{diag}\big(p_i(1-p_i)\big).
```

For any vector $v$, $v^\top X^\top SXv=\sum_ip_i(1-p_i)(x_i^\top v)^2\ge0$, so the Hessian is positive semidefinite and the loss is convex: every local minimum is global. The weights $p_i(1-p_i)\le\frac14$ also bound the curvature, so the loss is $\frac14\Vert X\Vert_2^2$-smooth.

Newton's method fits a local quadratic to the objective. Let the current score vector be $z=Xw$ and let $S$ be the diagonal matrix of curvatures defined above. Solve the linear system $X^\top SX\Delta=X^\top(y-p)$, then set the new weight vector to $w+\Delta$. If the columns of $X$ are independent and every probability lies strictly between zero and one, the Hessian is positive definite. With dependent columns or nearly saturated probabilities, a direct solve can be unreliable. Damping reduces the step when the local quadratic is a poor fit to the objective.

To connect the update with least squares, define $u=z+S^{-1}(y-p)$, a temporary response for the current step. The weighted squared loss $\frac12(Xw_{\mathrm{new}}-u)^\top S(Xw_{\mathrm{new}}-u)$ has normal equation $X^\top SXw_{\mathrm{new}}=X^\top Su$. Substitute the definition of $u$ on the right to get $X^\top SXw+X^\top(y-p)$. Subtracting $X^\top SXw$ from both sides recovers Newton's system for $\Delta$. Because $S$ and $u$ change at each iteration, this is called **iteratively reweighted least squares**. The temporary response is a derivation aid. An implementation can form the Newton system without dividing by the tiny entries of $S$.

### Why not squared error with a sigmoid?

With $L=\frac12(\sigma(z)-y)^2$, the gradient $(\sigma-y)\sigma(1-\sigma)$ nearly vanishes when the model is confidently wrong ($\sigma\approx1$ while $y=0$), so learning stalls exactly where it is most needed. The squared error composed with the sigmoid is also not convex in $w$. Cross-entropy is the negative log of the Bernoulli likelihood. Its score gradient $p-y$ stays close to one in magnitude when the prediction is confidently wrong, and the loss is convex in the weights.

### Perfect separation

Suppose a weight vector and intercept give positive scores to every positive example and negative scores to every negative one. Multiply both by a positive constant $c$. The decision boundary stays fixed, and the predicted probabilities get closer to the observed labels as $c$ grows. The training loss approaches zero, but every finite score places some probability on the wrong label, so no finite weight vector attains that infimum. This is **complete separation**. In quasi-complete separation some observations lie on the separating boundary, while moving in a separating direction still improves the likelihood on others. Fitted coefficients or their reported uncertainty can become very large in either case.

A positive quadratic penalty on all fitted coefficients makes the optimization prefer a finite vector. An unpenalized intercept can also be used when both labels occur and the other coefficients are penalized. Stopping early limits how far the current estimates move. It leaves the original likelihood problem unchanged. A later section describes when gradient descent points toward a maximum-margin separator as its norm grows.

### Softmax regression

With $K$ classes, give each class $k$ its own weight vector $w_k$ and score $z_k=w_k^\top x$, often called a **logit**. The **softmax** turns the scores into probabilities:

```math
p(y=k\mid x)=\frac{e^{z_k}}{\sum_{j=1}^Ke^{z_j}}.
```

The probabilities are positive and sum to one, and a larger score gives a larger probability. The loss for an example with true class $y$ is the negative log-probability of that class:

```math
-\log p(y\mid x)=-z_y+\log\sum_je^{z_j}.
```

Differentiate with respect to the score $z_k$. The first term contributes $-1$ if $k=y$ and $0$ otherwise. The second contributes $e^{z_k}/\sum_je^{z_j}=p_k$. So

```math
\frac{\partial}{\partial z_k}\left(-\log p(y\mid x)\right)=p_k-\mathbf 1[k=y],
```

once more the prediction minus the observation, with the observation written as a one-hot vector. With scores $(2,1,0)$ and true class 2 (the middle one), the probabilities are about $(0.665,0.245,0.090)$, and the gradient with respect to the scores is $(0.665,-0.755,0.090)$. Gradient descent raises the true class's score and lowers the others. Since $z_k=w_k^\top x$, the gradient for $w_k$ summed over examples is $\sum_i(p_{ik}-\mathbf 1[y_i=k])\thinspace x_i$. The loss is convex in the weights.

The model has more parameters than it needs. Adding the same vector $c$ to every $w_k$ adds $c^\top x$ to every score, and the softmax is unchanged, because the common factor $e^{c^\top x}$ cancels. So one class's weights can be fixed at zero, or a penalty can select one solution. With $K=2$ and $w_0=0$, the softmax gives $p(y=1\mid x)=\sigma(w_1^\top x)$, which is logistic regression.

### Class imbalance

With 1% positives, a classifier that always predicts negative is 99% accurate, and the cross-entropy is dominated by the majority class. Remedies are reweighting (multiplying the loss of class $k$ by $w_k$, often inversely proportional to frequency), resampling (oversampling the minority, undersampling the majority, or synthetic examples such as SMOTE), and choosing a decision threshold other than 0.5. These are not interchangeable. Reweighting by $w_k$ changes the estimated probabilities: a model trained with positives up-weighted by $r$ estimates odds inflated by $r$, so its probabilities must be corrected (divide the odds by $r$) before being used as probabilities. Often the better approach is to train on the natural distribution for calibrated probabilities and choose the threshold from the costs of errors, which Bayesian decision theory gives as follows: if a false positive costs $c_{FP}$ and a false negative $c_{FN}$, predict positive when $p>\frac{c_{FP}}{c_{FP}+c_{FN}}$. A deployment prevalence different from the training prevalence (label shift) also changes the posterior; Bayes' theorem gives the correction, multiplying the odds by the ratio of new to old prior odds (Chapter 11).

### Choose a threshold from costs and review capacity

Let $p$ be a calibrated probability that a transaction is fraudulent. In this example, missing a fraudulent transaction costs 1,000 dollars and a false alert costs 5 dollars. Assume a correct alert and a correct pass have zero incremental cost. The expected cost of flagging is $5(1-p)$ because only a negative flagged transaction incurs the cost. The expected cost of passing is $1000p$. Flag when $5(1-p)<1000p$, or $p>5/1005\approx0.005$. At equality the two decisions have equal expected cost under the stated assumptions.

A second question asks which of two already-chosen operating points to deploy. On the same held-out transaction stream, suppose the first misses 100 positives and produces 20,000 false alerts. The second misses only 50 positives and produces 40,000 false alerts. The first costs $100(1000)+20{,}000(5)=200{,}000$ dollars. The second costs $50(1000)+40{,}000(5)=250{,}000$ dollars. The 50 additional positives found save 50,000 dollars and the additional false alerts cost 100,000 dollars. Choose the first operating point if the comparison's error counts and costs reflect deployment. Check capacity using **all** alerts, which include flagged positives as well as false alerts. The two false-alert counts alone cannot determine whether either choice fits a given staffing limit.

If only a fixed number of reviews can be scheduled, rank by each decision's expected savings from review, here $1000p-5(1-p)$, and allocate the review slots to the largest positive savings. When costs vary by transaction, ranking by probability alone may change that allocation.

## The perceptron

Before logistic regression was standard, Rosenblatt's perceptron learned linear classifiers for labels $y\in\lbrace-1,+1\rbrace$ by a mistake-driven rule: for each example, if $y_iw^\top x_i\le0$, update $w\leftarrow w+y_ix_i$. It is stochastic gradient descent on the loss $\max(0,-y\thinspace w^\top x)$.

**Mistake bound (Novikoff).** Suppose $\Vert x_i\Vert\le R$ and some unit vector $w^\ast$ separates the data with margin $\gamma$: $y_iw^{\ast\top}x_i\ge\gamma$ for all $i$. Then, starting from $w=0$, the perceptron makes at most $(R/\gamma)^2$ mistakes.

*Proof.* Track two quantities after $k$ mistakes. Each update increases the alignment with $w^\ast$ by at least $\gamma$: $w_{k+1}^\top w^\ast=w_k^\top w^\ast+y_ix_i^\top w^\ast\ge w_k^\top w^\ast+\gamma$, so $w_k^\top w^\ast\ge k\gamma$. Each update increases the squared norm by at most $R^2$: $\Vert w_{k+1}\Vert^2=\Vert w_k\Vert^2+2y_iw_k^\top x_i+\Vert x_i\Vert^2\le\Vert w_k\Vert^2+R^2$, because the middle term is nonpositive on a mistake. So $\Vert w_k\Vert\le\sqrt kR$. By Cauchy-Schwarz, $k\gamma\le w_k^\top w^\ast\le\Vert w_k\Vert\le\sqrt kR$, giving $k\le R^2/\gamma^2$. $\square$

The bound is independent of the dimension and the number of examples: what matters is the margin relative to the data's scale. That idea leads directly to the maximum-margin classifiers of Chapter 8. On non-separable data the perceptron never converges; averaging the weight vectors over all steps (the averaged perceptron) gives a stable, well-performing classifier.

## Generalized linear models

### Three choices that define a GLM

Linear regression and logistic regression look different, but they share a structure. Both compute a **linear predictor** $z=w^\top x+b$ from the input, and both turn $z$ into a prediction of the mean of the response. Linear regression predicts the mean directly, $\mu=z$. Logistic regression predicts a probability, which is the mean of a 0/1 response, through $\mu=\sigma(z)$. A **generalized linear model** (GLM; Nelder and Wedderburn, 1972) makes this structure explicit with three choices. The first is a distribution for the response given the input, such as Gaussian, Bernoulli or Poisson. The second is the linear predictor $z=w^\top x+b$. The third is a **link function** $g$ that connects the conditional mean $\mu=\mathbb E[Y\mid x]$ to the linear predictor, $g(\mu)=z$.

The link exists because the mean often has a restricted range. A probability lies between 0 and 1, and an expected count is positive, but $z$ can be any real number. The logit link $g(\mu)=\log\frac{\mu}{1-\mu}$ maps $(0,1)$ to the whole real line, and the log link $g(\mu)=\log\mu$ maps positive numbers to the real line.

### Exponential families and the canonical link

The Gaussian, Bernoulli and Poisson distributions all belong to the **exponential family**: their probability can be written as

```math
p(y\mid\theta)=h(y)\exp\left(\theta y-A(\theta)\right).
```

Here $\theta$ is called the **natural parameter**, $h(y)$ does not depend on $\theta$, and $A(\theta)$, the **log-normalizer**, is whatever makes the probabilities sum to one. (Distributions with an extra dispersion parameter, such as the Gaussian with unknown variance, have a slightly longer form. The structure below is the same.)

For the Bernoulli distribution with $P(y=1)=p$, rewrite the probability as

```math
p^y(1-p)^{1-y}=\exp\left(y\log p+(1-y)\log(1-p)\right)=\exp\left(y\log\tfrac{p}{1-p}+\log(1-p)\right).
```

So $\theta=\log\frac{p}{1-p}$, the log-odds, and $A(\theta)=-\log(1-p)=\log(1+e^\theta)$. For the Poisson distribution with mean $\mu$, $e^{-\mu}\mu^y/y!=\frac{1}{y!}\exp\left(y\log\mu-\mu\right)$, so $\theta=\log\mu$ and $A(\theta)=e^\theta$.

The log-normalizer has a useful property: its derivative is the mean. To see this, start from the fact that probabilities sum to one, $\sum_yh(y)\exp(\theta y-A(\theta))=1$ for every $\theta$. Differentiate both sides with respect to $\theta$:

```math
\sum_yh(y)\left(y-A'(\theta)\right)\exp\left(\theta y-A(\theta)\right)=0\quad\Longrightarrow\quad\mathbb E[Y]-A'(\theta)=0.
```

So $\mu=A'(\theta)$. Check the Bernoulli case: $A'(\theta)=e^\theta/(1+e^\theta)=\sigma(\theta)=p$. For the Poisson case, $A'(\theta)=e^\theta=\mu$.

The **canonical link** is the choice that sets the natural parameter equal to the linear predictor, $\theta=z$. For the Bernoulli distribution this is the logit link, which gives logistic regression. For the Poisson distribution it is the log link. For the Gaussian with fixed variance it is the identity, which gives linear regression.

With the canonical link, every GLM has the same gradient. The negative log-likelihood of one observation is $A(z)-yz-\log h(y)$. Its derivative with respect to $z$ is

```math
A'(z)-y=\mu-y,
```

the prediction minus the observation. By the chain rule, the gradient with respect to $w$ is $(\mu-y)x$, and with respect to $b$ it is $\mu-y$. This is why linear regression, logistic regression and Poisson regression all have gradients of the form $X^\top(\mu-y)$. Their second derivative is $A''(z)$, which equals the variance of $Y$ and is never negative, so the negative log-likelihood is convex in $w$ for every canonical GLM.

### Poisson regression for counts

Counts, such as the number of clicks on a page or of failures of a machine, are often modelled with a Poisson distribution and the log link, $\mu=e^{w^\top x+b}$. Take one feature with $w=0.5$, $b=0$ and an input $x=2$. Then $z=1$ and the predicted mean count is $\mu=e\approx2.718$. If the observed count is $y=4$, the negative log-likelihood is $\mu-y\log\mu+\log y!=2.718-4+\log24\approx1.896$, and the gradient with respect to $z$ is $\mu-y\approx-1.282$. The negative gradient points toward increasing $z$, which raises the predicted mean toward the observed 4.

**Exposure and offsets.** Counts often come from observation periods of different lengths. Suppose events occur at rate $r=e^{w^\top x+b}$ per hour, and row $i$ was observed for $t_i>0$ hours. Its mean count is $t_ir$, and taking logarithms gives $\log\mu_i=\log t_i+w^\top x_i+b$. The known term $\log t_i$ enters the linear predictor with its coefficient fixed at one. It is called an **offset**. With a rate of 2 events per hour, a row observed for 3 hours has expected count 6.

**Overdispersion.** A Poisson distribution has variance equal to its mean. Real counts often vary more, for example because users differ in ways the features do not capture. The **negative binomial** distribution adds a parameter for this extra variance. For a positive, right-skewed continuous response, such as an insurance claim amount, a gamma GLM or a log-normal model may fit better.

### Robust and quantile regression

The squared loss lets a single outlier dominate, because its penalty grows with the square of the residual. The **Huber loss** with threshold $\delta$ is quadratic for small residuals and linear for large ones:

```math
\ell_\delta(r)=\begin{cases}\tfrac12r^2,&\lvert r\rvert\le\delta,\\\delta\left(\lvert r\rvert-\tfrac12\delta\right),&\lvert r\rvert>\delta.\end{cases}
```

The two pieces meet with the same value and slope at $\lvert r\rvert=\delta$. With $\delta=1$, a residual of 0.5 costs $0.125$, as under squared loss, but a residual of 3 costs $2.5$ instead of $4.5$. Large errors still count, but less.

Sometimes we want an interval or a pessimistic estimate rather than the mean. **Quantile regression** predicts the $\tau$-quantile of the response, the value below which a fraction $\tau$ of outcomes fall. It minimizes the **pinball loss**. With residual $r=y-q$ for a prediction $q$,

```math
\rho_\tau(r)=\begin{cases}\tau\thinspace r,&r\ge0,\\(\tau-1)\thinspace r,&r<0.\end{cases}
```

Under-predictions cost $\tau$ per unit and over-predictions cost $1-\tau$ per unit. With $\tau=0.9$ and an outcome of 10, predicting 8 costs $0.9\times2=1.8$, while predicting 12 costs $0.1\times2=0.2$. The loss pushes the prediction up, so that it rarely falls short. To see that the minimizer is the quantile, consider a constant prediction $q$ for a random outcome $Y$. Raising $q$ slightly lowers the loss by $\tau$ per unit for outcomes above $q$ and raises it by $1-\tau$ for outcomes below $q$. The expected change is $-\tau P(Y>q)+(1-\tau)P(Y< q)$. For a continuous distribution this is zero when $P(Y< q)=\tau$, which defines the $\tau$-quantile. Quantile regression is standard in forecasting, where it produces prediction intervals.

### Generative versus discriminative classifiers

Logistic regression models $p(y\mid x)$ directly. Such a model is called **discriminative**. A **generative** classifier models how the inputs are produced in each class, $p(x\mid y)$, together with the class frequencies $p(y)$, and then classifies with Bayes' rule, $p(y\mid x)\propto p(x\mid y)p(y)$.

**Linear discriminant analysis.** LDA assumes the inputs of each class are Gaussian with their own mean $\mu_k$ but a **shared** covariance matrix $\Sigma$. Write $\pi_k$ for the class frequencies. The Gaussian density of class $k$ is proportional to $\exp\left(-\frac12(x-\mu_k)^\top\Sigma^{-1}(x-\mu_k)\right)$, with a normalizing constant that is the same for both classes because they share $\Sigma$. The log-odds are therefore

```math
\log\frac{p(y=1\mid x)}{p(y=0\mid x)}=\log\frac{\pi_1}{\pi_0}-\tfrac12(x-\mu_1)^\top\Sigma^{-1}(x-\mu_1)+\tfrac12(x-\mu_0)^\top\Sigma^{-1}(x-\mu_0).
```

Expand each quadratic, $(x-\mu_k)^\top\Sigma^{-1}(x-\mu_k)=x^\top\Sigma^{-1}x-2\mu_k^\top\Sigma^{-1}x+\mu_k^\top\Sigma^{-1}\mu_k$. The term $x^\top\Sigma^{-1}x$ appears with opposite signs and cancels, leaving

```math
\log\frac{p(y=1\mid x)}{p(y=0\mid x)}=\underbrace{(\mu_1-\mu_0)^\top\Sigma^{-1}}_{w^\top}x+\underbrace{\log\frac{\pi_1}{\pi_0}-\tfrac12\mu_1^\top\Sigma^{-1}\mu_1+\tfrac12\mu_0^\top\Sigma^{-1}\mu_0}_{b}.
```

The log-odds are linear in $x$, so the posterior has exactly the logistic form, with $w=\Sigma^{-1}(\mu_1-\mu_0)$. In one dimension with $\mu_0=0$, $\mu_1=2$, variance 1 and equal class frequencies, the log-odds are $2x-2$. The boundary is at $x=1$, halfway between the means, and an input at $x=1.5$ has $P(y=1\mid x)=\sigma(1)\approx0.731$.

**What each approach buys.** The generative model implies the logistic form, but the reverse is false: many input distributions give logistic posteriors. The two approaches therefore trade off. When the Gaussian assumptions hold, LDA uses them to estimate the parameters more efficiently and needs fewer samples. Ng and Jordan (2001) showed that a generative classifier can approach its asymptotic error with a number of examples logarithmic in the dimension, against roughly linear for logistic regression. When the assumptions fail, logistic regression, which assumes less, reaches a lower error with enough data. If each class has its own covariance, the quadratic terms no longer cancel and the boundary is quadratic. That is **quadratic discriminant analysis**. **Naive Bayes** is the generative model that assumes the features are independent given the class.

## Model selection

### Parameters, hyperparameters, and three splits

Parameters are fitted by the training algorithm; hyperparameters (regularization strength, polynomial degree, learning rate, architecture) are chosen by the practitioner. Fitting parameters uses the training set; choosing hyperparameters, thresholds, and early-stopping points uses a validation set; the test set is used once, for the final estimate. Once the test score influences a model choice, the test set is part of the selection process. Repeatedly choosing the option with the best test score can select for chance fluctuations in that set.

### Cross-validation

Partition the examples into $K$ folds. For each fold, fit the entire training procedure on the other $K-1$ folds, then predict the held-out examples. Each example is evaluated once. With a per-example loss, averaging the held-out losses over all examples weights them equally. An unweighted average of fold means instead gives each fold equal weight, which differs when fold sizes differ. For a metric such as AUC, decide whether you want a within-fold metric or a metric calculated from pooled held-out predictions. They answer different questions.

Choose splits that match the deployment decision. For rare classes, stratification can keep class proportions comparable across folds. If several records come from the same user or document, place that entity in only one fold when the intended test is generalization to new entities. For forecasting, train on the past and test on later observations, using only inputs that would have been known at the forecast date. Fit preprocessing, feature selection, and target encodings on the training data available in each split. If you also use cross-validation to choose hyperparameters and have no fresh test set, put that selection in an inner split and use the outer folds to evaluate the entire selection procedure.

**One fit for ridge leave-one-out.** Hold the design and the ridge penalty fixed. For row $i$, let $x_i$ be its feature column and $y_i$ its target. With $A=X^\top X+\lambda I$, the all-data fit is $\hat w=A^{-1}X^\top y$. Let $\hat w_{-i}$ be the fit without that row. Its normal equation is $(A-x_ix_i^\top)\hat w_{-i}=X^\top y-x_i y_i$. Subtract it from the full equation to obtain

```math
A(\hat w-\hat w_{-i})=x_i(y_i-x_i^\top\hat w_{-i}).
```

Write $e_{-i}=y_i-x_i^\top\hat w_{-i}$ for the leave-one-out residual. Multiplying the equation by $x_i^\top A^{-1}$ gives $x_i^\top(\hat w-\hat w_{-i})=H_{ii}e_{-i}$, where $H_{ii}=x_i^\top A^{-1}x_i$ measures the influence of this row's target on its fitted response. The residual from the full fit is then $y_i-x_i^\top\hat w=(1-H_{ii})e_{-i}$. Thus $e_{-i}=(y_i-\hat y_i)/(1-H_{ii})$ when the deleted fit is well defined and $H_{ii}<1$. This shortcut does not account for a preprocessing transform refitted after deletion or for a penalty that changes with fold size.

The following example uses the mean-loss convention $\Vert Xw-y\Vert^2/(2n)+\lambda\Vert w\Vert^2/2$. Multiplying its stationary equation by $n$ gives $X^\top X+n\lambda I$, so the closed-form solve must use $n\lambda$ where the earlier summed-loss convention used its penalty coefficient. This matters when comparing software that normalizes the training loss differently.

```python
import numpy as np

def verify_ridge_objective():
    X = np.array([[1., 0.], [1., 1.], [1., 3.], [1., 4.]])
    y = np.array([1., 2., 1., 5.])
    n, d = X.shape
    penalty = .2
    gram = X.T @ X
    rhs = X.T @ y
    system = gram + n * penalty * np.eye(d)
    exact = np.linalg.solve(system, rhs)

    largest_curvature = np.linalg.eigvalsh(system)[-1] / n
    step = 1 / largest_curvature
    weights = np.zeros(d)
    for _ in range(500):
        gradient = X.T @ (X @ weights - y) / n + penalty * weights
        weights -= step * gradient
    np.testing.assert_allclose(weights, exact, atol=1e-10)

    # Keep the summed-loss penalty fixed when checking the deletion shortcut.
    for i, row in enumerate(X):
        leverage = row @ np.linalg.solve(system, row)
        shortcut = (y[i] - row @ exact) / (1 - leverage)
        kept = np.arange(n) != i
        X_kept, y_kept = X[kept], y[kept]
        refit = np.linalg.solve(
            X_kept.T @ X_kept + n * penalty * np.eye(d), X_kept.T @ y_kept)
        np.testing.assert_allclose(shortcut, y[i] - row @ refit, atol=1e-12)

verify_ridge_objective()
```

### Start with a baseline that uses the same split

For squared loss, the best constant for the training set is its mean. To see it, add and subtract that mean $\bar y$ in every residual $y_i-a$, where $a$ is the candidate constant. After squaring and summing, the cross term vanishes because $\sum_i(y_i-\bar y)=0$. This leaves the training sum of squares around $\bar y$ plus $N(a-\bar y)^2$, which is smallest at $a=\bar y$. Fit that constant on the training rows and compare both the baseline and the regression on the same held-out rows. For example, training targets of 1, 3 and 5 give a baseline of 3. If the held-out targets are 5 and 7, its mean squared error is $(2^2+4^2)/2=10$. Replacing 3 with the held-out mean of 6 would instead give an error of 1, but it would use the answers when predicting them.

### Underfitting, overfitting, and learning curves

Underfitting shows as high training and validation error with a small gap; the model is too simple or too regularized, or the optimization is unfinished. Overfitting shows as low training error and much higher validation error; the model has fitted noise. A learning curve plots both errors against training-set size. If they converge at a high value, more data will not help, and capacity must increase. If a large gap persists, more data, stronger regularization, or data augmentation will help. A validation curve plots both errors against a hyperparameter such as $\lambda$, showing the bias-variance trade-off directly. Chapter 12 explains why very large models can generalize despite interpolating, which complicates the classical U-shaped picture.

### Information criteria

Cross-validation refits the model many times. For models fitted by maximum likelihood, **information criteria** estimate out-of-sample quality from a single fit by penalizing the number of parameters. Let $\ell(\hat\theta)$ be the maximized log-likelihood on the training data, $k$ the number of fitted parameters and $N$ the number of examples. The **Akaike information criterion** and the **Bayesian information criterion** are

```math
\mathrm{AIC}=2k-2\ell(\hat\theta),\qquad\mathrm{BIC}=k\log N-2\ell(\hat\theta).
```

Lower is better for both. The term $-2\ell(\hat\theta)$ rewards fit, and the other term charges for complexity. The training log-likelihood is optimistic, because the parameters were chosen to fit those very data. Akaike showed that, for a correctly specified model and large $N$, this optimism is about $k$ on the log-likelihood scale, which is where the penalty $2k$ comes from. The theory section derives this. BIC comes from a different question, approximating the log of the marginal likelihood $p(\text{data}\mid\text{model})$. Its penalty $k\log N$ exceeds $2k$ as soon as $N>e^2\approx7.4$, so it favours smaller models.

The two can disagree. Suppose model A has $k=3$ parameters and log-likelihood $-120$, and model B has $k=5$ and log-likelihood $-117$, with $N=100$. Then $`\mathrm{AIC}_A=6+240=246`$ and $`\mathrm{AIC}_B=10+234=244`$, so AIC prefers B. But $`\mathrm{BIC}_A=3\log100+240\approx253.8`$ and $`\mathrm{BIC}_B=5\log100+234\approx257.0`$, so BIC prefers A. The disagreement reflects their aims. AIC targets predictive accuracy and tolerates extra parameters that might help. BIC is **consistent**: if the true model is among the candidates, it selects it with probability approaching one as $N$ grows.

Both criteria assume a correctly specified likelihood and a meaningful parameter count. They do not apply directly to regularized models, where shrunken coefficients do not count as full parameters, or to neural networks. Use cross-validation there.

### Encoding features

Categorical variables are one-hot encoded. With an intercept, including all $K$ indicators makes the columns sum to the intercept column, so $X$ is rank deficient (the "dummy variable trap"); drop one level or regularize. High-cardinality categories (user IDs, ZIP codes) make one-hot encoding sparse and huge; target encoding (replacing a category by its mean target, computed out-of-fold to avoid leakage), hashing, or learned embeddings are used instead. Missing values can be imputed (with statistics from the training split) and accompanied by a missingness indicator, which lets the model learn whether missingness itself is informative (Chapter 4).

## Feature construction is part of the fitted model

The estimator is not just its coefficient vector. Scaling constants, category vocabularies, imputation rules, feature selection, and encoding maps are learned objects that affect predictions. A valid comparison must fit the whole procedure using only the data allowed by its evaluation protocol.

### Reconstruct a leakage-safe cross-validation loop

For each outer training fold, fit the imputer, category handling, scaling, and estimator on that fold; apply those fitted transformations to the held-out fold. If hyperparameters are chosen, run an inner validation procedure confined to the outer training data. A feature selector that reads labels must also be inside the inner loop when its choices are tuned. Group or chronological boundaries apply to every stage, not only to the final coefficient fit.

Target encoding needs an additional distinction. For training rows, replacing a category by its own observed target mean leaks each row's target into its feature. Out-of-fold encodings generate training features using other folds, while the held-out validation or future observations use a map fitted on all the permitted training rows. A common smoothed map is $(s_c+\alpha\mu)/(n_c+\alpha)$, with category target sum $s_c$, count $n_c$, training-global mean $\mu$, and smoothing strength $\alpha$. Smoothing reduces variance for rare categories; it does not make own-row leakage disappear. Singleton categories illustrate the issue immediately: an unsmoothed training encoding equals the target itself. Unknown future categories need an explicit fallback.

For temporal data, ordinary shuffled out-of-fold encoding can still leak future outcomes into a past row. Use a time-respecting construction and account for label delays. For multiple rows per entity, decide whether the intended task predicts new entities or future behavior of existing ones. The evaluation split determines which historical entity information is legitimate; the phrase "use group folds" cannot replace that decision.

### Scaling and regularization must be interpreted together

If a feature is multiplied by $c$, an unregularized fitted linear predictor can preserve every prediction by dividing its coefficient by $c$, assuming equivalent model spaces and a well-defined fitted solution. An isotropic ridge penalty changes, however: the same function now incurs coefficient penalty scaled by $1/c^2$ in that direction. Standardizing features therefore changes the regularized statistical model, rather than merely speeding optimization. A rare binary feature scaled to unit variance can receive a very different effective penalty; inspect the desired prior or penalty convention instead of standardizing every data type automatically.

Interactions also change interpretation. In $\hat y=\beta_0+\beta_1x+\beta_2z+\beta_3xz$, the effect of $x$ at fixed $z$ is $\beta_1+\beta_3z$. A negative main coefficient does not imply a negative effect at every $z$. Centering $z$ changes what $\beta_1$ refers to without changing the representable functions. One-hot encoding nominal categories avoids inventing an order; ordinal encoding is appropriate only when its numeric structure and the model's response to it are intended. Hashing controls dimension and handles unseen categories, but collisions merge effects and can create cancellation. Track the encoding in the model artifact so that training and inference agree.

### Feature selection is an adaptive experiment

Filter methods rank features by a marginal statistic, wrapper methods evaluate subsets through a fitted model, and embedded methods select during fitting, as with lasso. A feature that is useless marginally can be essential through an interaction, while two individually strong correlated features can be redundant. Choosing the top feature among thousands using the full dataset and then cross-validating the selected feature gives optimistic results even if the final regression never sees a validation label directly. The choice already used that label.

**Stepwise selection** is the classical wrapper method. Forward selection starts with no features and repeatedly adds the one that most reduces the training error. Backward elimination starts with all of them and removes the least useful. For $p=20$ features, forward selection fits $20+19+\dots+1=210$ models, while trying every subset would need $2^{20}=1{,}048{,}576$. The saving comes from never revisiting a choice, and that is also the weakness.

Suppose $x_1=a+0.1b$ and $x_2=a-0.1b$, where $a$ and $b$ are independent with variance 1, and the target is $y=b$. Together the two features are perfect, since $y=5(x_1-x_2)$. Separately each has a correlation of only about 0.1 with $y$. A third feature $x_3$ is $y$ plus noise of variance 1. Forward selection picks $x_3$ first and, with two features allowed, reaches $R^2\approx0.5$, while the pair it never considers has $R^2=1$. Backward elimination finds the pair here, but it needs more rows than features and can fail in other cases. Choose the number of steps by cross-validation with the whole selection repeated inside each fold.

Use domain constraints and training-only selection, compare against an appropriate no-selection baseline, and assess stability across resamples. An unstable selected set can coexist with stable predictions when correlated features substitute for each other. Interpret selection stability and predictive performance separately. If inference about a coefficient follows data-dependent selection, ordinary pre-selection p-values need not be valid for that selected coefficient; either reserve confirmation data or use a justified selective-inference procedure.

### Rare classes: sampling changes probabilities and precision

Oversampling, undersampling, class weights, and threshold changes solve different problems. Class-weighted binary log loss with positive weight $w_1$ and negative weight $w_0$ has unrestricted optimum

```math
q(x)=\frac{w_1p(x)}{w_1p(x)+w_0(1-p(x))}.
```

At a fixed $x$, the expected loss is $-w_1p\log q-w_0(1-p)\log(1-q)$. Its derivative is $-w_1p/q+w_0(1-p)/(1-q)$. Setting the derivative to zero gives $w_1p(1-q)=w_0(1-p)q$. Collect the terms in $q$ to obtain the displayed optimum for positive weights and $0< p<1$. Its odds equal the true odds multiplied by $w_1/w_0$. Thus weighted training does not automatically return calibrated deployment probabilities. If weights are known and the ideal model assumptions hold, invert the odds transformation; with finite models, validate calibration on representative data. Threshold tuning cannot create discrimination absent from the score, but it may be the correct intervention when only the operating cost changed.

SMOTE interpolates between minority examples. It is a training-data transformation that belongs inside each fold, and its geometric assumptions can fail for categorical features, disconnected class regions, or physically constrained inputs. Synthetic minority points are not independent new evidence about the population and should not be counted as extra evaluation observations. Compare against simpler weighting and threshold baselines using the same evaluation protocol.

### Laboratory: own-row encoding and weighted-loss probabilities

```python
def pipeline_depth_checks():
    import numpy as np
    target = np.array([0., 1., 0., 1.])
    # Four singleton categories: the naive training map reveals every target.
    naive_encoding = target.copy()
    assert np.allclose(naive_encoding, target)
    probability, w1, w0 = 0.1, 9., 1.
    weighted = w1*probability/(w1*probability+w0*(1-probability))
    assert np.isclose(weighted, 0.5)
    recovered_odds = weighted/(1-weighted)*w0/w1
    assert np.isclose(recovered_odds/(1+recovered_odds), probability)
    x = np.array([1., 2., 3.])
    coefficient, scale = 2., 10.
    assert np.allclose(x*coefficient, (scale*x)*(coefficient/scale))
    assert (coefficient/scale)**2 < coefficient**2
    print("pipeline depth: target leakage, class-weight odds, scaling penalty passed")
pipeline_depth_checks()
```

## Statistical theory of linear models

The sections above derive the estimators: least squares, ridge, the lasso's soft-thresholding, logistic regression by IRLS, and information criteria by formula. An expert interview tests the statistical theory behind them. Why is least squares the best linear unbiased estimator, and under what assumption does that fail? Where does Akaike's penalty of $k$ come from, and when is it too small? What exactly characterises a lasso solution, and how many samples are needed to recover the true sparse support? What does gradient descent converge to when logistic regression has no finite maximiser? This section proves or sketches each, and tests it.

### Gauss–Markov and the sampling theory of least squares

**Theorem (Gauss–Markov).** In $y=X\beta+\varepsilon$ with $X$ fixed of full column rank, $\mathbb E\varepsilon=0$ and $\mathrm{Cov}(\varepsilon)=\sigma^2I$, the least-squares estimator $\hat\beta=(X^\top X)^{-1}X^\top y$ has the smallest covariance, in the positive-semidefinite order, among all estimators that are linear in $y$ and unbiased for every $\beta$.

*Proof.* Any linear estimator is $\tilde\beta=Cy$; unbiasedness for every $\beta$ means $CX=I$. Write $C=(X^\top X)^{-1}X^\top+D$; then $CX=I$ forces $DX=0$. The covariance is $\sigma^2CC^\top=\sigma^2(X^\top X)^{-1}+\sigma^2DD^\top$, because the cross terms contain $DX=0$. Since $DD^\top\succeq0$, the covariance exceeds that of $\hat\beta$ unless $D=0$. $\square$

Each hypothesis does work. Linearity and unbiasedness exclude ridge and the lasso, whose bias buys lower mean squared error (Chapter 12's bias–variance decomposition, and Stein's phenomenon in Chapter 4), so "best" here is a statement about a restricted class. Homoscedasticity is what makes the identity weighting optimal: with $\mathrm{Cov}(\varepsilon)=\sigma^2\Omega$, the best linear unbiased estimator is generalised least squares, $(X^\top\Omega^{-1}X)^{-1}X^\top\Omega^{-1}y$, and least squares remains unbiased but its usual standard errors are wrong; the sandwich covariance of Chapter 4 corrects them without requiring $\Omega$. Normality is not needed for the theorem. It is needed for exact small-sample inference: under Gaussian errors $\hat\beta\sim\mathcal N(\beta,\sigma^2(X^\top X)^{-1})$, the residual sum of squares is $\sigma^2\chi^2_{n-p}$ independently of $\hat\beta$, and the familiar $t$ and $F$ statistics follow (Chapter 4 derives the $t$ law).

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# Gauss-Markov: OLS against another linear unbiased estimator (weighted least squares with wrong weights).
def lm_gauss_markov(seed=701, n=60, reps=20000):
    g = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), g.uniform(-1, 1, n)]); beta = np.array([1.0, 2.0])
    W = np.diag(g.uniform(0.2, 5, n))                                  # arbitrary weights: still linear and unbiased
    A_ols = np.linalg.solve(X.T @ X, X.T); A_w = np.linalg.solve(X.T @ W @ X, X.T @ W)
    E = g.standard_normal((reps, n)); Y = X @ beta + E                 # homoscedastic noise, sigma = 1
    b_ols = Y @ A_ols.T; b_w = Y @ A_w.T
    print(f'slope: OLS mean {b_ols[:,1].mean():.4f} var {b_ols[:,1].var():.5f} (theory {np.linalg.inv(X.T@X)[1,1]:.5f}); '
          f'other linear unbiased mean {b_w[:,1].mean():.4f} var {b_w[:,1].var():.5f}')
lm_gauss_markov()
```

With a 60-point design and unit noise, the least-squares slope has sampling variance 0.05409 over 20,000 replications, against the theoretical 0.05380; a weighted least-squares estimator with arbitrary weights is also unbiased (mean 1.9993 against the true 2) but has variance 0.07451.

### Regression diagnostics: collinearity, leverage and influence

Two questions come up whenever a fitted coefficient looks strange. Is it poorly determined because the features overlap? Or is it decided by one unusual row?

**Collinearity.** Two features that move together leave little evidence about which one matters. To see the cost, regress feature $j$ on all the other columns, including the intercept, and call the residual $r_j$. It is the part of feature $j$ that the others cannot reproduce. The least-squares coefficient depends on nothing else:

```math
\hat\beta_j=\frac{r_j^\top y}{\Vert r_j\Vert^2}.
```

To check this, write $y=X\hat\beta+e$ and multiply by $r_j^\top$. The fit residual $e$ is orthogonal to every column, and $r_j$ is a combination of columns, so $r_j^\top e=0$. Also, $r_j$ is orthogonal to every column except $j$. Only $\hat\beta_jr_j^\top x_j$ remains, and $r_j^\top x_j=\Vert r_j\Vert^2$ because $x_j$ is $r_j$ plus a combination of the other columns.

With independent noise of variance $\sigma^2$, the variance of this ratio is $\sigma^2/\Vert r_j\Vert^2$. Let $S_j$ be the sum of squares of feature $j$ around its mean, and let $R_j^2$ be the fraction of it that the other features explain. Then $\Vert r_j\Vert^2=S_j(1-R_j^2)$, and

```math
\mathrm{Var}(\hat\beta_j)=\frac{\sigma^2}{S_j}\cdot\mathrm{VIF}_j,\qquad \mathrm{VIF}_j=\frac1{1-R_j^2}.
```

The **variance inflation factor** (VIF) is the price of overlap. For two features with correlation 0.9, $R^2=0.81$ and the VIF is $1/0.19\approx5.26$, so the standard error is 2.29 times larger than with uncorrelated features. At correlation 0.99 the VIF is about 50.3 and the standard error is 7.1 times larger. This is how a regression can have a high $R^2$ while no single coefficient is significant, and how signs can flip when a few rows change.

Collinearity harms the interpretation of single coefficients. It does little harm to predictions at points that follow the same feature pattern, because the errors in the two coefficients cancel there. It does harm predictions where the pattern breaks. The responses are to collect data in which the features vary separately, to combine or drop features when their separate effects are not the question, or to use ridge, which accepts bias in return for lower variance. Common cutoffs of 5 or 10 for the VIF are conventions, not theorems.

**Leverage.** The fitted values are $\hat y=Hy$ with $H=X(X^\top X)^{-1}X^\top$. The diagonal entry $h_i$ is the leverage of row $i$: how much the fitted value at $i$ moves when $y_i$ moves by one unit. It depends only on the features and lies between 0 and 1. The leverages add up to $p$, the number of coefficients, because the trace of $H$ equals the trace of the $p\times p$ identity matrix. With one feature and an intercept, $h_i=1/n+(x_i-\bar x)^2/S$, so rows far from the mean have high leverage.

**Influence.** A row changes the fit only if it has leverage and also disagrees with the others. **Cook's distance** combines the two:

```math
D_i=\frac{e_i^2}{p\thinspace s^2}\cdot\frac{h_i}{(1-h_i)^2},\qquad s^2=\frac{\Vert e\Vert^2}{n-p}.
```

It equals the total squared change in all fitted values when row $i$ is removed, divided by $ps^2$.

**Example.** Take $x=0,1,2,3,10$ and $y=1,2,3,4,2$. The first four points lie exactly on $y=1+x$. The fitted slope on all five is 0.025, and without the last point it is 1. The leverages are 0.363, 0.277, 0.223, 0.201 and 0.936, with sum 2. The last point's residual is only $-0.57$, smaller in size than three of the other four, because the line has been pulled toward it. Its Cook's distance is about 22, where values above 1 already call for a look.

Looking only at residuals would therefore miss the row that decides the answer. A high-influence row is not automatically an error. Check how it was recorded, report the fit with and without it, and consider a robust loss. A Huber loss limits large residuals, but it does not protect against high leverage, since such a point can have a small residual.

```python
import numpy as np
def ols_diagnostics(X, y):
    n, p = X.shape; Q, R = np.linalg.qr(X); beta = np.linalg.solve(R, Q.T @ y)
    h = (Q**2).sum(1); e = y - X @ beta; s2 = e @ e / (n - p)
    return beta, h, e, e**2 * h / (p * s2 * (1 - h)**2)
d7_x = np.array([0., 1, 2, 3, 10]); d7_y = np.array([1., 2, 3, 4, 2]); d7_X = np.column_stack([np.ones(5), d7_x])
d7_b, d7_h, d7_e, d7_D = ols_diagnostics(d7_X, d7_y)
print("slope", d7_b[1].round(3), "leverage", d7_h.round(3), "residuals", d7_e.round(2), "Cook", d7_D.round(2))
d7_out = np.linalg.lstsq(d7_X[:4], d7_y[:4], rcond=None)[0]; d7_change = d7_X @ (d7_b - d7_out)
assert np.isclose(d7_change @ d7_change / (2 * (d7_e @ d7_e / 3)), d7_D[4]) and np.isclose(d7_h.sum(), 2)
d7_rng = np.random.default_rng(71); d7_Z = d7_rng.normal(size=(200, 2))
d7_Z -= d7_Z.mean(0); d7_Z = np.linalg.qr(d7_Z)[0]                         # two centered orthonormal columns
for rho in (0.9, 0.99):
    d7_A = np.column_stack([np.ones(200), d7_Z[:, 0], rho * d7_Z[:, 0] + np.sqrt(1 - rho**2) * d7_Z[:, 1]])
    d7_v = np.linalg.inv(d7_A.T @ d7_A)[1, 1]                              # S = 1 and sigma = 1, so this is the VIF
    assert np.isclose(d7_v, 1 / (1 - rho**2)); print(f"correlation {rho}: VIF {d7_v:.2f}, standard error x{np.sqrt(d7_v):.2f}")
```

### Where Akaike's penalty comes from

In a nested model family, adding a parameter cannot make the best training likelihood worse. A fitted parameter can also pick up random features of the training sample, so the training likelihood tends to overstate its performance on fresh data.

Let $\theta^\ast$ be the parameter that maximizes the population log-likelihood. Let $s_i=\nabla_\theta\log p_{\theta^\ast}(y_i\mid x_i)$ be observation $i$'s score vector, and let $\bar s$ be its sample mean. Define $A$ as the negative expected Hessian of a single observation's log-likelihood and $B$ as the covariance of its score. Assume independent observations, a regular interior optimum, finite information and invertible $A$. For $n$ observations, the leading term of the fitted parameter error is $\Delta=\hat\theta-\theta^\ast\approx A^{-1}\bar s$: the first-order condition is approximately $0=\bar s-A\Delta$. In particular, $\mathrm{Cov}(\Delta)\approx A^{-1}BA^{-1}/n$.

On the training data, substituting the approximate fit into the quadratic expansion gives a gain of $n(\bar s^\top\Delta-\Delta^\top A\Delta/2)\approx n\Delta^\top A\Delta/2$. For fresh observations whose sizes and law match the training sample, the expected first-order term is zero because their scores have zero mean and are independent of $\Delta$. Their expected log-likelihood therefore loses approximately $n\Delta^\top A\Delta/2$. The two half-terms add to $n\Delta^\top A\Delta$. Using the approximate covariance of $\Delta$, its expectation is

```math
n\mathrm{tr}\big(A\mathrm{Cov}(\Delta)\big)\approx \mathrm{tr}(A^{-1}B).
```

With a correctly specified, regular likelihood, the information identity gives $A=B$. The trace is then the number $k$ of fitted parameters. Akaike's information criterion adds $2k$ to $-2$ times the fitted training log-likelihood. Under misspecification, Takeuchi's criterion uses $2\mathrm{tr}(A^{-1}B)$ on the same scale.

The derivation is asymptotic in $n$ with $k$ fixed. For Gaussian linear regression with $k$ coefficients and an estimated noise variance, the optimism under a fixed design can be computed exactly. With residual sum of squares $\mathrm{RSS}\sim\sigma^2\chi^2_{n-k}$ and $\hat\sigma^2=\mathrm{RSS}/n$, the difference between the training and test log-likelihoods is $\tfrac12(\Vert y'-X\hat\beta\Vert^2/\hat\sigma^2-n)$, where $y'$ is a fresh response at the same design. Its expectation is

```math
\frac12\Big(\frac{(n+k)n}{n-k-2}-n\Big)=\frac{n(k+1)}{n-k-2},
```

provided $n>k+2$. The prediction error is the sum of the fresh noise and the error in the original fitted mean. Their expected squared lengths are $\sigma^2n$ and $\sigma^2k$, respectively, and their cross term averages to zero. This numerator is independent of the original residual sum of squares. Under Gaussian noise, the fitted mean uses the noise projected onto the design's column space and the residuals use the orthogonal projection. The fresh noise is independent of both. Finally, the inverse of a $\chi^2_m$ variable has mean $1/(m-2)$ for $m>2$, giving $\mathbb E[1/\hat\sigma^2]=n/(\sigma^2(n-k-2))$. For $k\ll n$ this is $k+1$ (the $k$ coefficients plus the variance), recovering AIC; for $k$ a sizeable fraction of $n$ it is much larger, which is the corrected criterion AICc (Hurvich and Tsai 1989). Mallows' $C_p=\mathrm{RSS}+2\sigma^2\mathrm{df}$ is the same idea for squared error, with $\mathrm{df}=\mathrm{tr}(H)$ for a linear smoother $\hat y=Hy$, and the closed-form leave-one-out residual $e_i/(1-H_{ii})$ (derived for ridge in the model-selection section above) estimates the same quantity without $\sigma^2$. BIC replaces $2k$ by $k\log n$ because it approximates the log marginal likelihood (Laplace's approximation), a different target: BIC is consistent for selecting a true finite model, AIC is efficient for prediction when no model is true, and no criterion is both.

```python
# Akaike's bias: the training log-likelihood overstates the test log-likelihood by about k.
def lm_aic_bias(seed=702, n=200, reps=8000):
    g = np.random.default_rng(seed)
    for k in (2, 10, 40):
        gap = []
        for r in range(reps):
            X = g.standard_normal((n, k)); w = g.standard_normal(k) / math.sqrt(k)
            y = X @ w + g.standard_normal(n); yt = X @ w + g.standard_normal(n)   # same design, fresh noise
            b = np.linalg.lstsq(X, y, rcond=None)[0]; s2 = np.mean((y - X @ b) ** 2)
            gap.append(0.5 * (np.sum((yt - X @ b) ** 2) / s2 - n))     # log-likelihood(train) - log-likelihood(test)
        print(f'k={k:2d} coefficients (+1 variance): mean train-minus-test log-likelihood {np.mean(gap):6.2f}; '
              f'(standard error {np.std(gap)/math.sqrt(reps):.2f}); AIC k+1 = {k+1}; exact n(k+1)/(n-k-2) = {n*(k+1)/(n-k-2):.2f}')
with threadpool_limits(1):
    lm_aic_bias()
```

At $n=200$, the measured optimism over 8,000 replications is 2.92, 11.58 and 51.93 (standard errors 0.17, 0.18 and 0.26) for $k=2$, 10 and 40, against the exact values 3.06, 11.70 and 51.90 and AIC's $k+1=3$, 11 and 41: AIC underestimates the optimism by about 21 percent at $k/n=0.2$.

### What characterises a lasso solution, and when it finds the truth

**Optimality conditions.** The lasso objective $\frac1{2n}\Vert y-Xw\Vert^2+\lambda\Vert w\Vert_1$ is convex but not differentiable, and $\hat w$ is a minimiser if and only if zero is in its subdifferential:

```math
\frac1nX^\top(y-X\hat w)=\lambda s,\qquad s_j=\mathrm{sign}(\hat w_j)\text{ if }\hat w_j\ne0,\quad s_j\in[-1,1]\text{ if }\hat w_j=0.
```

Every active feature has residual correlation exactly $\pm\lambda$, and every inactive feature has correlation at most $\lambda$ in absolute value. Three consequences follow. At $\lambda\ge\lambda_{\max}=\Vert X^\top y\Vert_\infty/n$ the solution is zero, which is how a regularisation path is started. As $\lambda$ decreases, the active set changes only when an inactive correlation reaches $\lambda$ or an active coefficient crosses zero, and between those events $\hat w$ is linear in $\lambda$; following those events exactly is the LARS–lasso homotopy (Efron, Hastie, Johnstone and Tibshirani 2004). And the conditions certify a solution computed by any algorithm, which is the practical test of a lasso implementation. The solution is unique when the columns of $X$ are in general position (Tibshirani 2013), which holds with probability one for continuous features but fails for duplicated or perfectly collinear ones, the case of the grouping-effect paragraph above. A further result is useful for model selection: the number of nonzero coefficients is an unbiased estimate of the lasso's degrees of freedom (Zou, Hastie and Tibshirani 2007), so $C_p$ and AIC apply along the path with $\mathrm{df}=|\mathrm{support}|$.

**Prediction and estimation error.** Suppose $y=Xw^\ast+\varepsilon$ with $w^\ast$ supported on $s$ coordinates and Gaussian noise of variance $\sigma^2$, with standardised columns, $\Vert x_j\Vert^2=n$. Fix a failure probability $\delta\in(0,1)$ and take $\lambda=2\sigma\sqrt{2\log(2p/\delta)/n}$. *Basic inequality.* Optimality of $\hat w$ against $w^\ast$ gives $\frac1{2n}\Vert X(\hat w-w^\ast)\Vert^2\le\frac1n\varepsilon^\top X(\hat w-w^\ast)+\lambda(\Vert w^\ast\Vert_1-\Vert\hat w\Vert_1)$. To control the noise term, note that each entry $x_j^\top\varepsilon/n$ is Gaussian with mean zero and variance $\sigma^2\Vert x_j\Vert^2/n^2=\sigma^2/n$. The Gaussian tail bound gives $P(\lvert x_j^\top\varepsilon/n\rvert>t)\le2e^{-nt^2/(2\sigma^2)}$, and a union bound over the $p$ columns gives $P(\Vert X^\top\varepsilon/n\Vert_\infty>t)\le2p\thinspace e^{-nt^2/(2\sigma^2)}$. With $t=\lambda/2=\sigma\sqrt{2\log(2p/\delta)/n}$ the exponent is $-\log(2p/\delta)$, so this probability is at most $\delta$. On the complementary event, which has probability at least $1-\delta$, Hölder's inequality $\lvert a^\top b\rvert\le\Vert a\Vert_\infty\Vert b\Vert_1$ shows that the noise term is at most $\frac\lambda2\Vert\hat w-w^\ast\Vert_1$. Let $S$ be the set of nonzero entries of $w^\ast$. On $S$, the triangle inequality gives $\Vert w^\ast_S\Vert_1-\Vert w^\ast_S+\Delta_S\Vert_1\le\Vert\Delta_S\Vert_1$. Outside $S$, the new penalty is exactly $\Vert\Delta_{S^c}\Vert_1$. Therefore

```math
\frac{\|X\Delta\|^2}{2n}
\le \frac{3\lambda}{2}\|\Delta_S\|_1-\frac{\lambda}{2}\|\Delta_{S^c}\|_1 .
```

The left side is nonnegative, so $\Vert\Delta_{S^c}\Vert_1\le3\Vert\Delta_S\Vert_1$. This restricts the possible errors to a cone. Suppose the design satisfies the **restricted eigenvalue** condition $\Vert X\Delta\Vert^2/n\ge\kappa^2\Vert\Delta\Vert^2$ for all vectors in this cone. Dropping the negative term and using Cauchy–Schwarz, $\Vert\Delta_S\Vert_1\le\sqrt s\thinspace\Vert\Delta\Vert_2$, gives $\kappa^2\Vert\Delta\Vert_2^2\le 3\lambda\sqrt s\thinspace\Vert\Delta\Vert_2$. When $\Delta\ne0$, divide by its norm. The resulting bound is $\Vert\hat w-w^\ast\Vert_2\le 3\lambda\sqrt s/\kappa^2=O(\sigma\sqrt{s\log(p/\delta)/n}/\kappa^2)$ with probability at least $1-\delta$ (Bickel, Ritov and Tsybakov 2009). Compared with least squares on a known, well-conditioned support, this bound carries a factor of $\sqrt{\log p}$ from controlling noise across all $p$ features. The restricted-eigenvalue condition is much weaker than invertibility of $X^\top X$, which fails whenever $p>n$; random Gaussian designs satisfy it once $n$ is of order $s\log p$.

**Support recovery** is harder than estimation. Exact recovery of the sign pattern requires, in addition to large enough nonzero coefficients, the **irrepresentable condition** $\Vert X_{S^c}^\top X_S(X_S^\top X_S)^{-1}\mathrm{sign}(w^\ast_S)\Vert_\infty<1$ (Zhao and Yu 2006): no inactive feature may be too well explained by the active ones. Under suitable asymptotic conditions, a strict bound below one supports consistent sign recovery. A violation above one can prevent it. The exact boundary case needs separate analysis. Strong correlations can therefore make feature selection unreliable even when predictions are accurate. For Gaussian designs with independent columns, Wainwright (2009) showed a sharp threshold: recovery succeeds with high probability when $n>2s\log(p-s)$ times a constant slightly above one and fails below it.

```python
# Lasso: KKT conditions at the solution, and exact support recovery as n crosses 2 s log(p - s).
from sklearn.linear_model import Lasso
def lm_lasso_kkt(seed=703, n=100, p=50):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, p)); w = np.zeros(p); w[:5] = 2.0; y = X @ w + g.standard_normal(n)
    lam = 0.2
    fit = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y)
    c = X.T @ (y - X @ fit.coef_) / n                        # sklearn objective: ||y - Xw||^2/(2n) + lam ||w||_1
    act = fit.coef_ != 0
    print(f'lasso KKT: active |c_j - lam sign(w_j)| max {np.abs(c[act] - lam*np.sign(fit.coef_[act])).max():.1e}; '
          f'inactive max |c_j| {np.abs(c[~act]).max():.4f} <= lam {lam}; lambda_max = ||X^T y||_inf / n = {np.abs(X.T@y).max()/n:.3f}')
def lm_support_recovery(seed=704, p=256, s=8, reps=50, sigma=0.5):
    g = np.random.default_rng(seed)
    n_star = 2 * s * math.log(p - s)
    for factor in (0.5, 1.0, 1.5, 2.5):
        n = int(factor * n_star); ok = 0
        for r in range(reps):
            X = g.standard_normal((n, p)); w = np.zeros(p); w[:s] = g.choice([-1.0, 1.0], s)
            y = X @ w + sigma * g.standard_normal(n)
            lam = 2 * sigma * math.sqrt(2 * math.log(p) / n)
            coef = Lasso(alpha=lam, fit_intercept=False, max_iter=20000).fit(X, y).coef_
            ok += np.array_equal(coef != 0, w != 0)
        print(f'n = {factor} x 2 s log(p-s) = {n:3d}: exact support recovered in {ok}/{reps} trials')
with threadpool_limits(1):
    lm_lasso_kkt(); lm_support_recovery()
```

On a 100-by-50 problem the computed lasso solution satisfies the optimality conditions to rounding: active features have residual correlation equal to $\lambda\thinspace\mathrm{sign}(w_j)$ within $1.4\times10^{-13}$, and the largest inactive correlation is 0.1887, below $\lambda=0.2$; the path starts at $\lambda_{\max}=2.406$. With $p=256$, $s=8$ and independent Gaussian features, exact support recovery succeeds in 0 of 50 trials at half of $n^\ast=2s\log(p-s)\approx88$, 21 of 50 at $n^\ast$, 48 of 50 at $1.5n^\ast$ and 49 of 50 at $2.5n^\ast$.

### The implicit bias of gradient descent on separable data

When the classes are linearly separable, the logistic loss has no finite minimiser (the separation paragraph above), and gradient descent drives $\Vert w_t\Vert$ to infinity. The direction is not arbitrary. **Theorem (Soudry, Hoffer, Nacson, Gunasekar and Srebro 2018).** For data strictly separable by a plane through the origin and a sufficiently small constant step, gradient descent on the logistic loss satisfies $w_t=\hat u\log t+\rho_t$. Here $\hat u$ is the minimum-norm weight vector with signed margin at least one on every training example. The residual $\Vert\rho_t\Vert$ is $O(\log\log t)$ in general and bounded for almost every separable dataset. Dividing by $\log t$ makes the residual term tend to zero in either case. Normalizing the weight vector therefore gives $w_t/\Vert w_t\Vert\to\hat u/\Vert\hat u\Vert$. The angle to this direction can improve as slowly as $1/\log t$. The exact rate depends on the geometry of the support vectors. [Soudry et al., Theorems 3 and 5](https://www.jmlr.org/papers/volume19/18-188/18-188.pdf)

*Intuition.* As $\Vert w\Vert$ grows, the gradient $\sum_i\sigma(-y_iw^\top x_i)y_ix_i$ is dominated by the examples with the smallest margins, because their weights $\sigma(-m_i)\approx e^{-m_i}$ are exponentially larger than the others'. The update therefore becomes a nonnegative combination of the support vectors, which is exactly the form of the SVM solution in the dual (Chapter 8), and the stationarity conditions of the hard-margin problem appear in the limit. The logarithmic rate is the important practical fact: the margin improves for millions of steps after the training loss is negligible, so training longer on separable data changes the classifier's direction and its calibration (logits grow like $\log t$) even though the training loss looks converged. The result extends to multiclass cross-entropy and, in modified forms, to homogeneous neural networks (Lyu and Li 2020), where gradient descent converges in direction to a KKT point of a margin-maximisation problem; it does not hold for the squared loss, whose implicit bias is the minimum-norm interpolant instead (Chapter 1). Chapter 12 places these results in the theory of implicit regularisation.

```python
# Implicit bias: gradient descent on separable logistic regression turns toward the max-margin direction.
from scipy.optimize import minimize
def lm_implicit_bias(seed=705, n=40, d=10, T=200000):
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, d)); yv = np.sign(X @ g.standard_normal(d)); A = X * yv[:, None]
    Q = A @ A.T                                              # hard-margin SVM through the origin, solved in the dual
    res = minimize(lambda a: (0.5 * a @ Q @ a - a.sum(), Q @ a - 1), np.zeros(n), jac=True, method='L-BFGS-B',
                   bounds=[(0, None)] * n, options={'ftol': 1e-15, 'gtol': 1e-12, 'maxiter': 10000})
    u = A.T @ res.x; u /= np.linalg.norm(u)
    print(f'max-margin direction: normalised margin {(A @ u).min():.4f}, {(res.x > 1e-8).sum()} support vectors')
    w = np.zeros(d)
    for t in range(1, T + 1):
        w += A.T @ (1 / (1 + np.exp(A @ w))) / n             # gradient step on the mean logistic loss, step 1
        if t in (10, 100, 1000, 10000, 100000, 200000):
            ang = math.degrees(math.acos(min(1.0, w @ u / np.linalg.norm(w))))
            print(f't={t:>6}: ||w|| {np.linalg.norm(w):6.2f}, margin {(A @ w).min() / np.linalg.norm(w):.4f}, '
                  f'angle {ang:6.2f} deg, angle x ln t {ang * math.log(t):6.1f}')
with threadpool_limits(1):
    lm_implicit_bias()
```

On 40 separable points in 10 dimensions, the hard-margin direction has normalised margin 0.3154 with 9 support vectors. Gradient descent's normalised margin rises from 0.0350 after 10 steps to 0.2789 after 200,000, while the angle to the max-margin direction falls from 27.36 to 8.40 degrees; the product of the angle and $\ln t$ is nearly constant (97.0 to 102.5 from $t=100$ on), the $1/\log t$ law.

**Exercise 7.T1.** A colleague argues that ridge regression cannot be better than least squares because Gauss–Markov says least squares is best. What is the flaw? **Solution.** Gauss–Markov compares only linear *unbiased* estimators. Ridge is linear but biased, and its mean squared error, bias squared plus variance, is smaller than least squares' for a range of $\lambda$ whenever $\sigma^2>0$ (the derivative of its MSE at $\lambda=0$ is negative). The theorem says nothing about biased estimators.

**Exercise 7.T2.** A Gaussian linear regression with 80 fitted coefficients and one estimated variance is trained on 300 examples. It is compared by AIC with a regression with 20 coefficients and one estimated variance. Is the comparison trustworthy? **Solution.** Not at face value. For Gaussian regression the exact optimism is $n(k+1)/(n-k-2)$, which for $k=80$, $n=300$ is about 111 rather than AIC's 81, so AIC under-penalises the larger model by about 30 log-likelihood units. Use AICc or cross-validation; under misspecification the penalty is $\mathrm{tr}(A^{-1}B)$ in any case.

**Exercise 7.T3.** The lasso selects feature 7 but not feature 12, which is correlated 0.95 with it, and the team concludes that feature 12 is irrelevant. What do the optimality conditions say? **Solution.** They say only that feature 12's residual correlation is at most $\lambda$ after feature 7 is in the model. With correlated features the irrepresentable condition fails easily, so the lasso's choice between them is not evidence about which one matters; with exactly duplicated features the solution is not even unique. Check stability across bootstrap samples, use the elastic net, or test the feature directly.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# Ridge: closed form, the SVD shrinkage view, and leave-one-out in closed form.
N, d = 100, 10
X = rng.standard_normal((N, d)); w_true = rng.standard_normal(d)
y = X @ w_true + 0.5 * rng.standard_normal(N)
lam = 5.0
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)
U, s, Vt = np.linalg.svd(X, full_matrices=False)
w_svd = Vt.T @ ((s / (s**2 + lam)) * (U.T @ y))
print(np.allclose(w_ridge, w_svd), "df =", (s**2 / (s**2 + lam)).sum())
H = X @ np.linalg.solve(X.T @ X + lam * np.eye(d), X.T)
loo_fast = (y - H @ y) / (1 - np.diag(H))
loo_slow = []
for i in range(N):
    m = np.arange(N) != i
    wi = np.linalg.solve(X[m].T @ X[m] + lam * np.eye(d), X[m].T @ y[m])
    loo_slow.append(y[i] - X[i] @ wi)
print(np.allclose(loo_fast, loo_slow))         # True: N refits for the price of one

# Lasso by coordinate descent with soft thresholding.
def soft(z, t): return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)
def lasso_cd(X, y, lam, iters=200):
    w = np.zeros(X.shape[1]); r = y.copy(); col_sq = (X ** 2).sum(0)
    for _ in range(iters):
        for j in range(X.shape[1]):
            r += X[:, j] * w[j]                  # partial residual without feature j
            w[j] = soft(X[:, j] @ r, lam) / col_sq[j]
            r -= X[:, j] * w[j]
    return w
w_sparse_true = np.zeros(d); w_sparse_true[:3] = [3.0, -2.0, 1.5]
y2 = X @ w_sparse_true + 0.3 * rng.standard_normal(N)
print(np.round(lasso_cd(X, y2, lam=20.0), 3))   # most coordinates exactly zero
print("lambda_max =", np.abs(X.T @ y2).max())  # all-zero solution above this

# Logistic regression: gradient descent versus Newton (IRLS).
Xc = np.column_stack([np.ones(N), rng.standard_normal((N, 2))])
w_star = np.array([-0.5, 2.0, -1.0])
yc = (rng.random(N) < 1 / (1 + np.exp(-Xc @ w_star))).astype(float)
def nll_grad_hess(w):
    z = Xc @ w; p = 1 / (1 + np.exp(-z))
    nll = np.sum(np.maximum(z, 0) - z * yc + np.log1p(np.exp(-np.abs(z))))
    return nll, Xc.T @ (p - yc), Xc.T @ (Xc * (p * (1 - p))[:, None])
w = np.zeros(3)
for it in range(8):
    nll, g, Hs = nll_grad_hess(w)
    w -= np.linalg.solve(Hs, g)
    print(it, round(nll, 6), np.linalg.norm(g))    # gradient norm collapses quadratically
w_gd = np.zeros(3)
for _ in range(5000):
    w_gd -= 0.01 * nll_grad_hess(w_gd)[1]
print(w, w_gd)                                   # same optimum, far more GD iterations

# Perceptron on separable data: mistakes stay below (R/gamma)^2.
Xp = rng.standard_normal((200, 2)); u = np.array([1.0, 1.0]) / np.sqrt(2)
keep = np.abs(Xp @ u) > 0.3; Xp = Xp[keep]; yp = np.sign(Xp @ u)
R, gamma = np.linalg.norm(Xp, axis=1).max(), np.abs(Xp @ u).min()
w, mistakes = np.zeros(2), 0
for epoch in range(100):
    changed = False
    for xi, yi in zip(Xp, yp):
        if yi * (w @ xi) <= 0:
            w += yi * xi; mistakes += 1; changed = True
    if not changed: break
print(mistakes, "<=", (R / gamma) ** 2)
```

## Practice fitting ridge regression two ways

Use the objective $L(w,b)=\Vert Xw+b\mathbf1-y\Vert_2^2/(2n)+\lambda\Vert w\Vert_2^2/2$. Here $n$ counts the training rows, $w$ contains one coefficient per column, and $b$ is an unpenalized intercept. Setting the derivative for $b$ to zero gives $b=\bar y-\bar x^\top w$. Therefore the closed-form fit can center both $X$ and $y$, solve $(X_c^\top X_c+n\lambda I)w=X_c^\top y_c$, then recover $b$. The factor $n$ appears because the squared-error term is an average. With a summed squared loss, the same written value of $\lambda$ corresponds to a different regularization strength.

For a three-row training set with inputs 9, 10 and 11 and targets 1, 3 and 5, the centered inputs are $-1,0,1$ and the centered targets are $-2,0,2$. With $\lambda=2/3$, the numerator of the scalar normal equation is 4 and its denominator is $2+3(2/3)=4$, giving $w=1$ and $b=-7$. The checks below compare the closed form with a gradient-based fit and test predictions separately from parameters.

```python
import numpy as np

def ridge_fit(X, y, penalty):
    mean_x = X.mean(axis=0)
    mean_y = y.mean()
    centered_x = X - mean_x
    centered_y = y - mean_y
    gram = centered_x.T @ centered_x
    w = np.linalg.solve(gram + len(y) * penalty * np.eye(X.shape[1]),
                        centered_x.T @ centered_y)
    return w, mean_y - mean_x @ w

x_demo = np.array([[9.0], [10.0], [11.0]])
y_demo = np.array([1.0, 3.0, 5.0])
penalty_demo = 2 / 3
w_demo, b_demo = ridge_fit(x_demo, y_demo, penalty_demo)
assert np.allclose(w_demo, [1.0]) and np.isclose(b_demo, -7.0)

center_demo = x_demo - x_demo.mean(axis=0)
w_gd_demo = np.zeros(1)
b_gd_demo = 0.0
for _ in range(100):
    error = center_demo @ w_gd_demo + b_gd_demo - y_demo
    w_gd_demo -= 0.25 * (center_demo.T @ error / len(y_demo) + penalty_demo * w_gd_demo)
    b_gd_demo -= 0.25 * error.mean()
assert np.allclose(x_demo @ w_demo + b_demo, center_demo @ w_gd_demo + b_gd_demo)
```

## Practice fitting binary logistic regression from logits

Fit the mean binary loss with an unpenalized intercept. The stable score formula above gives the training loss. To calculate the sigmoid, set $e=\exp(-|z|)$. For nonnegative scores use $1/(1+e)$. For negative scores use $e/(1+e)$. Both branches only exponentiate nonpositive inputs. Fit and predict with the same feature scaling. A threshold of 0.5 corresponds to a score of zero, so prediction at that threshold can compare scores directly.

Take four inputs whose feature is always zero. Three labels are one and one is zero. Start with $w=b=0$, so every probability is $1/2$. The intercept gradient is $(1/2+1/2+1/2+1/2-3)/4=-1/4$. The first step at learning rate one makes the intercept $1/4$. With no varying features, the fit is a constant probability. The gradient becomes zero when that probability equals $3/4$, so the optimal intercept is $\log(3)$.

```python
import numpy as np

def sigmoid_stable(logits):
    exp_term = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1 / (1 + exp_term), exp_term / (1 + exp_term))

def binary_losses(logits, y):
    return np.maximum(logits, 0) - y * logits + np.log1p(np.exp(-np.abs(logits)))

def logistic_fit(X, y, step_size, steps):
    weight = np.zeros(X.shape[1])
    intercept = 0.0
    for _ in range(steps):
        error = sigmoid_stable(X @ weight + intercept) - y
        weight -= step_size * (X.T @ error) / len(y)
        intercept -= step_size * error.mean()
    return weight, intercept

binary_X = np.zeros((4, 1))
binary_y = np.array([1., 1., 1., 0.])
first_weight, first_intercept = logistic_fit(binary_X, binary_y, 1.0, 1)
assert first_weight[0] == 0 and first_intercept == 0.25
binary_weight, binary_intercept = logistic_fit(binary_X, binary_y, 1.0, 200)
binary_score = binary_X @ binary_weight + binary_intercept
assert np.isclose(binary_intercept, np.log(3))
assert np.allclose(sigmoid_stable(binary_score), 0.75)
assert np.all(binary_score >= 0)
with np.errstate(over="raise", divide="raise", invalid="raise"):
    extreme_scores = np.array([-1000.0, 1000.0, 0.0])
    assert np.allclose(sigmoid_stable(extreme_scores), [0., 1., 0.5])
    assert np.allclose(binary_losses(extreme_scores, np.array([1., 0., 1.])),
                       [1000., 1000., np.log(2)])
```

## Interview questions with model answers

**"Derive the normal equations, and say how you would actually solve least squares."** Set the gradient $X^\top(Xw-y)$ to zero; geometrically, the residual must be orthogonal to the column space. Solve with QR or `lstsq`, or Cholesky on $X^\top X+\lambda I$ if regularized, never with an explicit inverse, because forming $X^\top X$ squares the condition number.

**"Why does the lasso give sparse solutions and ridge does not?"** The $\ell_1$ penalty's subgradient at zero is an interval, so a coefficient whose data correlation is weaker than $\lambda$ stays exactly at zero (soft thresholding); geometrically, the $\ell_1$ ball has corners on the axes. The $\ell_2$ penalty's gradient vanishes at zero, so it only shrinks proportionally.

**"Why is logistic regression trained with cross-entropy rather than MSE?"** Cross-entropy is the Bernoulli negative log-likelihood, it is convex in the weights, and its gradient $p-y$ does not vanish when the model is confidently wrong; MSE through a sigmoid is nonconvex and saturates.

**"What happens to logistic regression on linearly separable data?"** The maximum-likelihood estimate does not exist; the weights grow without bound and the probabilities go to 0 or 1. Regularize or stop early; gradient descent converges in direction to the max-margin separator.

**"How do you interpret a logistic-regression coefficient of 0.7?"** A one-unit increase in that feature, holding others fixed, multiplies the odds by $e^{0.7}\approx2.0$; the effect on the probability depends on the baseline probability.

**"Your training error is low and validation error high. What do you do?"** Confirm there is no leakage or bug and that the split matches deployment; then regularize (stronger penalty, early stopping, augmentation), reduce capacity, or get more data, guided by learning curves.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Linear models are the most common setting for "breadth" questions in applied-scientist loops, because they let an interviewer test regularization, probability, and evaluation in a few minutes. The difficulty is in the follow-ups, which these answers anticipate.

**Q1 (math). "Derive the bias–variance decomposition of the expected squared error."** Let $y=f(x)+\varepsilon$ with $\mathbb{E}[\varepsilon]=0$ and $\mathrm{Var}(\varepsilon)=\sigma^2$, and let $\hat f$ be trained on a random dataset $D$ independent of the test noise. At a fixed $x$, write $`\bar f(x)=\mathbb{E}_D[\hat f(x)]`$. Then $y-\hat f=(f-\bar f)+(\bar f-\hat f)+\varepsilon$. Squaring and taking expectations over $D$ and $\varepsilon$, all cross terms vanish: $\mathbb{E}[\varepsilon]=0$ with $\varepsilon$ independent of $D$, and $`\mathbb{E}_D[\bar f-\hat f]=0`$ with $f-\bar f$ fixed. So $`\mathbb{E}[(y-\hat f(x))^2]=(f(x)-\bar f(x))^2+\mathrm{Var}_D(\hat f(x))+\sigma^2`$: squared bias, variance, and irreducible noise. For ridge regression with a growing penalty, the bias increases and the variance decreases. Two follow-ups are common. The decomposition is exact only for squared error; for 0–1 loss there is no clean additive version. And the classical U-shaped picture is not the whole story for overparameterized models, whose variance can fall again past the interpolation threshold (double descent, Chapter 12).

**Q2 (math). "For an orthonormal design, derive the ridge and lasso solutions."** With $X^\top X=I$, the least-squares solution is $\hat\beta^{\text{OLS}}=X^\top y$, and the objective $\tfrac12\Vert y-X\beta\Vert^2$ equals $\tfrac12\Vert\beta-\hat\beta^{\text{OLS}}\Vert^2$ plus a constant, so the problem separates into one-dimensional problems. Ridge, $\tfrac12(\beta_j-b_j)^2+\tfrac\lambda2\beta_j^2$, gives $\beta_j=b_j/(1+\lambda)$: every coefficient is shrunk by the same factor and none becomes zero. Lasso, $\tfrac12(\beta_j-b_j)^2+\lambda\vert\beta_j\vert$, has subgradient optimality condition $0\in\beta_j-b_j+\lambda\thinspace\partial\vert\beta_j\vert$, whose solution is soft thresholding, $\beta_j=\mathrm{sign}(b_j)\max(\vert b_j\vert-\lambda,0)$: coefficients smaller than $\lambda$ in magnitude become exactly zero and the rest move towards zero by $\lambda$. Best-subset selection with an $\ell_0$ penalty gives hard thresholding instead. Soft thresholding is the proximal operator of the $\ell_1$ norm, which is why lasso is solved by coordinate descent or proximal gradient methods (ISTA, FISTA) rather than in closed form.

**Q3 (depth). "You duplicate a feature column. What happens to OLS, ridge, and lasso?"** OLS: the design becomes rank-deficient, $X^\top X$ is singular, and the solution is not unique; any split of the original coefficient $\beta$ into $\beta_a+\beta_b=\beta$ fits equally well, and the minimum-norm solution splits it equally. Ridge: the penalty $\beta_a^2+\beta_b^2$ subject to $\beta_a+\beta_b$ fixed is minimized by the equal split, so ridge gives each copy half of the weight, and the effective penalty on the original feature is halved; the fitted values change slightly because of that. Lasso: the penalty $\vert\beta_a\vert+\vert\beta_b\vert$ is the same for every split with equal signs, so a nonzero optimal combined coefficient can be split among the copies in more than one way. If the combined coefficient is zero, the minimum-penalty split is zero on both copies. This is the motivation for the elastic net, whose quadratic term restores uniqueness and the grouping effect (correlated features get similar coefficients). The same reasoning applies to nearly duplicated features, which are common after one-hot encoding with a full set of dummies plus an intercept.

**Q4 (stats). "You duplicate every row of the training set. What happens to the coefficients and to their reported standard errors?"** The OLS coefficients do not change, since $X^\top X$ and $X^\top y$ both double. The reported standard errors shrink by a factor of $\sqrt2$ (slightly more because the residual degrees of freedom also grow), because the formula $\hat\sigma^2(X^\top X)^{-1}$ assumes independent observations. They are wrong: no new information was added. The same error occurs in practice when the same user appears many times, when data are augmented and then treated as independent for inference, or when overlapping time windows are used as separate examples. The fix is to cluster standard errors by the true independent unit or to resample that unit in a bootstrap (Chapter 4, Q6). With a summed data loss, duplicating every row is equivalent to halving the penalty strength, since the data term doubles and the penalty stays fixed. With a mean data loss, the objective and penalty balance stay unchanged.

**Q5 (depth). "You train logistic regression on a dataset undersampled to 50/50 positives and negatives, but the true positive rate is 1%. How do you fix the predicted probabilities?"** If negatives are kept with probability $r$ and all positives kept, Bayes' rule shows that the odds in the sampled data are the true odds divided by $r$: $`\mathrm{odds}_{\text{sample}}(x)=\mathrm{odds}_{\text{true}}(x)/r`$. For logistic regression this is a pure intercept shift: subtract $-\log r$, that is, add $\log r$ to the logit. Here, keeping 1% of negatives makes the training set roughly balanced, and the correction adds $\log0.01\approx-4.6$ to the logit. In the laboratory, with a true intercept of $-5$ and 2% of negatives kept, the fitted intercept is $-1.10$ and the corrected one $-5.01$, while the slope is estimated correctly without any correction. Alternatively, weight the negatives by $1/r$ in the loss. The slopes are consistent without correction if the model is well specified. The same argument applies to any probabilistic classifier: for a calibrated model, the posterior can be corrected for a known change of class prior by $`p'\propto p\thinspace\pi'_k/\pi_k`$, renormalized (Chapter 63's laboratory does this for a prevalence shift). Ranking metrics such as AUC are unaffected by the correction, but thresholds and expected-cost decisions are.

**Q6 (stats). "Can $R^2$ be negative? Does adding a feature ever reduce it?"** On the training data with an intercept, OLS $R^2=1-\mathrm{RSS}/\mathrm{TSS}$ lies in $[0,1]$, and adding a feature can never decrease it, because the larger model can set the new coefficient to zero. This is why adjusted $R^2$, $1-(1-R^2)(n-1)/(n-d-1)$, or cross-validated error is used for model comparison. On held-out data, $R^2$ is negative whenever the model predicts worse than the constant equal to the test mean, which happens with overfitting, distribution shift, or a model fitted without an intercept. Without an intercept, even training $R^2$ as usually computed can be negative or misleading. Interviewers also ask what $R^2$ does not tell you: it says nothing about whether the relationship is causal, whether residuals are structured (plot them), or whether the error is acceptable in the units that matter.

**Q7 (stats). "The residual variance of your regression grows with the fitted value. Is OLS still valid?"** The coefficient estimates remain unbiased under heteroscedasticity, as long as the mean is correctly specified, but they are no longer the most efficient linear unbiased estimates, and the usual standard errors are wrong, typically too small where variance is large. Remedies: heteroscedasticity-robust (Huber–White, "sandwich") standard errors, $(X^\top X)^{-1}X^\top\mathrm{diag}(\hat e_i^2)X(X^\top X)^{-1}$, which keep the OLS estimate and fix inference; weighted least squares with weights inversely proportional to the variance, which improves efficiency if the variance model is right; or a transformation such as the logarithm when the noise is multiplicative. For counts, a Poisson or negative-binomial GLM models the mean–variance relation directly (Q8). For prediction intervals, which is often what the business needs, the variance must be modelled explicitly, for instance with quantile regression (Q9).

**Q8 (breadth). "What is a generalized linear model, and why is Poisson regression fitted on the log scale?"** A GLM has three parts: a distribution from the exponential family for $y$ given $x$, a linear predictor $\eta=x^\top\beta$, and a link $g$ with $g(\mathbb{E}[y\mid x])=\eta$. Linear regression uses a Gaussian with identity link; logistic regression a Bernoulli with logit link; Poisson regression a Poisson with log link, so $\mathbb{E}[y\mid x]=e^{x^\top\beta}$, which is positive and makes effects multiplicative: a unit increase in $x_j$ multiplies the expected count by $e^{\beta_j}$. The canonical link of each family makes the log-likelihood concave in $\beta$ and the gradient equal to $X^\top(y-\mu)$, the same form as in logistic regression, and Newton's method becomes iteratively reweighted least squares. Exposure, such as the number of days observed, enters as an offset $\log t_i$ with coefficient fixed to one. If the variance exceeds the mean (overdispersion), the Poisson standard errors are too small, and a negative-binomial model or quasi-Poisson correction is needed.

**Q9 (math). "Which loss do you minimize to predict the median? The 90th percentile?"** For a constant prediction $c$, $\mathbb{E}\vert y-c\vert$ has derivative $P(y< c)-P(y>c)$, which is zero when $c$ is a median, so absolute error targets the median while squared error targets the mean. The pinball (quantile) loss $\rho_\tau(u)=u(\tau-\mathbb{1}[u<0])$ with $u=y-c$ has derivative $-\tau P(y>c)+(1-\tau)P(y< c)$, zero when $P(y< c)=\tau$, so it targets the $\tau$-quantile; $\tau=0.9$ gives the 90th percentile. Quantile regression fits $x^\top\beta_\tau$ with this loss, as a linear program, and fitting several $\tau$ gives prediction intervals without assuming a noise distribution. Huber's loss, quadratic for small residuals and linear for large ones, is the compromise between mean efficiency and robustness to outliers. The interview trap is to claim that MAE is "more robust" without saying that it also estimates a different quantity when the noise is skewed.

**Q10 (depth). "Does standardizing features change the fitted model?"** For OLS without regularization, standardizing is an invertible linear change of variables, so predictions are unchanged and coefficients rescale accordingly; only interpretability and numerical conditioning change. For ridge and lasso, the penalty treats all coefficients alike, so the scale of a feature determines how strongly it is penalized: measuring a feature in millimetres instead of metres multiplies its coefficient's natural size by $1/1000$ and makes it effectively unpenalized. Standardization is therefore part of the model, and the scaling statistics must be computed on the training fold only, then applied to validation data, or cross-validation is optimistically biased. Gradient-based optimization is affected even without regularization, because poorly scaled features create an ill-conditioned Hessian (Chapter 5, Q1). Tree models are invariant to monotone transformations of individual features and do not need scaling.

**Q11 (stats). "In a regression of house price on size and number of rooms, the coefficient on rooms is negative. Is that a bug?"** Not necessarily. A coefficient is the effect of changing that variable while holding the others fixed. Holding size fixed, more rooms means smaller rooms, which buyers may value less, so a negative partial coefficient can coexist with a positive marginal correlation between rooms and price. Collinearity between size and rooms also inflates the variance of both coefficients, so the sign may be unstable across samples; check the variance inflation factors and the confidence interval, which may include zero. The interview lesson is that coefficients in multiple regression answer a ceteris paribus question that is often not the question asked, and that interpreting them causally requires the causal reasoning of Chapter 4.

**Q12 (debugging). "Your cross-validated error is excellent, but the model fails in production. List the likely causes in a linear-model pipeline."** Leakage through preprocessing: feature scaling, imputation, feature selection, or target encoding fitted on the full dataset before splitting lets information from validation folds enter training. Leakage through grouping: rows from the same customer, patient, or session in both training and validation folds, so the model memorizes identities; use group k-fold. Leakage through time: random splits of temporal data let the model use the future; use forward-chaining splits. Target leakage: a feature that is recorded after, or because of, the outcome (a "refund issued" flag when predicting fraud). And distribution shift between the historical data and production. Each has a corresponding check: rebuild the pipeline so that every fitted transformation is inside the cross-validation loop, compare random-split and group- or time-split performance, and inspect the features with the largest coefficients for plausibility.

**Q13 (math). "Multinomial logistic regression with $K$ classes has $K$ weight vectors. Is that one too many?"** Yes: the softmax is invariant to adding the same vector to every class's weights, $\mathrm{softmax}(W x+c^\top x\mathbf 1)=\mathrm{softmax}(Wx)$, so the unregularized likelihood has a flat direction and the parameters are not identifiable; fixing one class's weights to zero (the reference class) gives an identifiable model with $K-1$ vectors, and for $K=2$ it reduces to binary logistic regression with $w=w_1-w_0$. With an $\ell_2$ penalty, the redundant direction is resolved automatically, since the penalty is minimized when the weights sum to zero across classes, so in practice the full parametrization is used with regularization. Neural classifiers keep all $K$ outputs for the same reason, and the redundancy explains why adding a constant to all logits changes nothing (Chapter 2, Q1).

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.linear_model import Lasso, Ridge, LogisticRegression
rng = np.random.default_rng(0)

# Q1: bias-variance decomposition by simulation for ridge on a fixed design.
n, d = 40, 10; Xf = rng.standard_normal((n, d)); beta = rng.standard_normal(d); x0 = rng.standard_normal(d); sigma = 1.0
for lam in (0.0, 5.0, 50.0):
    preds = []
    for _ in range(4000):
        yv = Xf @ beta + sigma * rng.standard_normal(n)
        b = np.linalg.solve(Xf.T @ Xf + lam * np.eye(d), Xf.T @ yv); preds.append(x0 @ b)
    preds = np.array(preds); ytest = x0 @ beta + sigma * rng.standard_normal(preds.size)
    bias2 = (preds.mean() - x0 @ beta) ** 2; var = preds.var()
    print(f"Q1 lambda={lam:5.1f}: bias^2 {bias2:.3f}  var {var:.3f}  bias^2+var+sigma^2 {bias2 + var + 1:.3f}  measured MSE {np.mean((ytest - preds) ** 2):.3f}")

# Q2: orthonormal design: ridge shrinks by 1/(1+lambda), lasso soft-thresholds.
Q, _ = np.linalg.qr(rng.standard_normal((100, 5))); y2 = Q @ np.array([3.0, -0.5, 1.2, 0.05, -2.0]) + 0.1 * rng.standard_normal(100)
bols = Q.T @ y2; lam = 0.8
lasso = Lasso(alpha=lam / 100, fit_intercept=False, tol=1e-10, max_iter=100000).fit(Q, y2).coef_   # sklearn uses (1/2n)||.||^2 + alpha|.|
soft = np.sign(bols) * np.maximum(np.abs(bols) - lam, 0)
ridge = Ridge(alpha=lam, fit_intercept=False).fit(Q, y2).coef_
print("Q2 lasso vs soft-threshold:", np.abs(lasso - soft).max(), " ridge vs b/(1+lambda):", np.abs(ridge - bols / (1 + lam)).max())

# Q3: duplicated feature: ridge splits equally, lasso arbitrarily.
x = rng.standard_normal((200, 1)); y3 = 2 * x[:, 0] + 0.1 * rng.standard_normal(200); X3 = np.hstack([x, x])
print("Q3 ridge coefs:", np.round(Ridge(alpha=1.0).fit(X3, y3).coef_, 4), " lasso coefs:", np.round(Lasso(alpha=0.01).fit(X3, y3).coef_, 4))

# Q4: duplicating rows leaves coefficients unchanged and shrinks naive standard errors.
X4 = np.column_stack([np.ones(50), rng.standard_normal(50)]); y4 = X4 @ [1.0, 0.5] + rng.standard_normal(50)
def ols_se(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b; s2 = r @ r / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
b1, se1 = ols_se(X4, y4); b2, se2 = ols_se(np.vstack([X4, X4]), np.concatenate([y4, y4]))
print("Q4 coef change:", np.abs(b1 - b2).max(), " SE ratio:", np.round(se1 / se2, 3))

# Q5: undersampling negatives shifts the logistic intercept by -log r.
N = 400_000; xs = rng.standard_normal(N); pt = 1 / (1 + np.exp(-(-5.0 + 1.0 * xs))); yt = rng.random(N) < pt
r = 0.02; keep = yt | (rng.random(N) < r)
m = LogisticRegression(C=1e6).fit(xs[keep, None], yt[keep])
print("Q5 base rate:", round(yt.mean(), 4), " fitted intercept:", round(m.intercept_[0], 3), " corrected:", round(m.intercept_[0] + np.log(r), 3), " true: -5.0; slope:", round(m.coef_[0, 0], 3))

# Q6: test R^2 can be negative.
Xtr = rng.standard_normal((20, 15)); ytr = rng.standard_normal(20); Xte = rng.standard_normal((200, 15)); yte = rng.standard_normal(200)
bb = np.linalg.lstsq(np.column_stack([np.ones(20), Xtr]), ytr, rcond=None)[0]; pred = np.column_stack([np.ones(200), Xte]) @ bb
print("Q6 test R^2 of an overfitted model:", round(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2), 3))

# Q9: pinball loss minimizer is the quantile.
ys = rng.exponential(size=100_000); cs = np.linspace(0, 4, 2001)
pin = lambda c, tau: np.mean(np.maximum(tau * (ys - c), (tau - 1) * (ys - c)))
best = cs[np.argmin([pin(c, 0.9) for c in cs])]
print("Q9 argmin pinball(0.9):", round(best, 3), " empirical 0.9-quantile:", round(np.quantile(ys, 0.9), 3), " argmin |.|:", round(cs[np.argmin([np.mean(np.abs(ys - c)) for c in cs])], 3), " median:", round(np.median(ys), 3))

# Q10: rescaling a feature changes the lasso fit but not OLS predictions.
X10 = rng.standard_normal((100, 3)); y10 = X10 @ [1.0, 1.0, 0.3] + 0.5 * rng.standard_normal(100); S = np.diag([1, 1, 1000.0])
p_ols = X10 @ np.linalg.lstsq(X10, y10, rcond=None)[0]; p_ols_s = (X10 @ S) @ np.linalg.lstsq(X10 @ S, y10, rcond=None)[0]
print("Q10 OLS prediction change:", np.abs(p_ols - p_ols_s).max())
print("Q10 lasso coefs original / rescaled-then-mapped-back:", np.round(Lasso(alpha=0.2).fit(X10, y10).coef_, 3), np.round(Lasso(alpha=0.2).fit(X10 @ S, y10).coef_ * np.diag(S), 3))

# Q11: negative partial coefficient with positive marginal correlation.
size = rng.normal(100, 20, 5000); rooms = size / 25 + rng.normal(0, 0.5, 5000); price = 3 * size - 10 * rooms + rng.normal(0, 20, 5000)
print("Q11 corr(rooms, price):", round(np.corrcoef(rooms, price)[0, 1], 3), " partial coef on rooms:", round(np.linalg.lstsq(np.column_stack([np.ones(5000), size, rooms]), price, rcond=None)[0][2], 2))

# Q13: softmax invariance to adding the same vector to each class.
W = rng.standard_normal((3, 4)); c = rng.standard_normal(4); xv = rng.standard_normal(4)
sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print("Q13 softmax change:", np.abs(sm(W @ xv) - sm((W + c) @ xv)).max())
```

## Exercises

**Exercise 7.1.** Show that adding a feature never increases the training mean squared error of least squares, and explain why that makes training error a poor model-selection criterion.

*Solution.* The column space with the extra feature contains the old one, so the projection of $y$ onto it is at least as close. Training error therefore always favours larger models; validation error or a penalized criterion is needed.

**Exercise 7.2.** For an orthonormal design, compare the ridge, lasso, and best-subset estimates of a coefficient whose least-squares value is $z$.

*Solution.* Ridge: $z/(1+\lambda)$, proportional shrinkage. Lasso: $\mathrm{sign}(z)\max(|z|-\lambda,0)$, soft thresholding. Best subset with penalty $\lambda$ on the count of nonzeros: hard thresholding, $z\cdot\mathbf 1[|z|>\sqrt{2\lambda}]$ (keep a coefficient when its contribution $z^2/2$ to the fit exceeds $\lambda$).

**Exercise 7.3.** Derive the gradient and Hessian of Poisson regression with log link and show the loss is convex.

*Solution.* $L=\sum_i(e^{w^\top x_i}-y_iw^\top x_i)$ up to constants. $\nabla L=\sum_i(\mu_i-y_i)x_i$ with $\mu_i=e^{w^\top x_i}$, and $\nabla^2L=\sum_i\mu_ix_ix_i^\top\succeq0$.

**Exercise 7.4.** A logistic model is trained with positives up-weighted by a factor 10. It outputs $p=0.6$ for an example. What is the probability under the natural class balance?

*Solution.* The weighted model's odds are inflated by 10: odds $0.6/0.4=1.5$ become $1.5/10=0.15$, so $p\approx0.13$.

**Exercise 7.5.** Show that LDA with shared covariance yields $w=\Sigma^{-1}(\mu_1-\mu_0)$ and find the intercept.

*Solution.* Expanding the quadratic forms in the log-odds, the $x^\top\Sigma^{-1}x$ terms cancel, the linear terms give $(\mu_1-\mu_0)^\top\Sigma^{-1}x$, and the constants give $b=\log\frac{\pi_1}{\pi_0}-\frac12\mu_1^\top\Sigma^{-1}\mu_1+\frac12\mu_0^\top\Sigma^{-1}\mu_0$.

**Exercise 7.6.** You standardize features using the mean and standard deviation of the full dataset, then run 5-fold cross-validation. Is the estimate biased, and in which direction?

*Solution.* Yes. The validation fold influenced a transformation that was supposed to be learned from the training fold. That changes the procedure being evaluated. The direction of the resulting error in the reported score depends on the data and the procedure. Put preprocessing inside the cross-validation pipeline.

**Exercise 7.7 (very common).** A linear regression of house price on 12 features has $R^2=0.85$. The coefficient of "number of rooms" is negative, its standard error is large, and it changes sign when you refit on a different month. The model's test error is stable. Explain and say what you would do.

*Solution.* Rooms and floor area are strongly correlated, so the coefficient of rooms answers a specific question: how does price change with one more room at the same area? More rooms in the same area means smaller rooms, so a negative value is possible. The large standard error and the changing sign suggest the data hardly determine it. Compute the VIF of each feature. If rooms has $R_j^2=0.95$ on the others, the VIF is 20 and the standard error is $\sqrt{20}\approx4.5$ times what it would be without overlap. Predictions stay stable because errors in the rooms and area coefficients offset each other for ordinary houses.

If only prediction matters, keep both features and use ridge. If the coefficient matters, state the question first. Dropping area gives the total association of price with rooms, which is a different quantity and not a corrected version of the first. Do not remove a feature only because its sign looks wrong.

**Exercise 7.8 (hard).** Show that the residual of row $i$ when the model is fitted without it equals $e_i/(1-h_i)$. Then compute it for the last point of the leverage example.

*Solution.* Let $\hat y_{(i)}$ be the prediction for row $i$ from the fit without it. Now refit on all rows, but with $y_i$ replaced by $\hat y_{(i)}$. The fit without row $i$ is still optimal: it minimizes the error on the other rows and has zero error on row $i$. So the fitted value at $i$ for this altered target is $\hat y_{(i)}$. Fitted values are linear in the targets, and changing $y_i$ by $\hat y_{(i)}-y_i$ moves the fitted value at $i$ by $h_i$ times that change:

```math
\hat y_{(i)}=\hat y_i+h_i(\hat y_{(i)}-y_i).
```

Subtract both sides from $y_i$ and write $d=y_i-\hat y_{(i)}$. Then $d=e_i+h_id$, so $d=e_i/(1-h_i)$. For the last point, $e=-0.573$ and $h=0.936$ give $d\approx-9$. Directly, the line $1+x$ predicts 11 at $x=10$, and $2-11=-9$. The formula also gives leave-one-out cross-validation from a single fit.

```python
import numpy as np
assert np.isclose(d7_e[4] / (1 - d7_h[4]), -9)
d7_a, d7_t = np.linalg.qr(d7_rng.normal(size=(5000, 3)))[0][:, :2].T * np.sqrt(5000)          # variance 1, orthogonal
d7_F = np.column_stack([d7_a + 0.1 * d7_t, d7_a - 0.1 * d7_t, d7_t + d7_rng.normal(size=5000)])
def d7_r2(cols): r = d7_t - d7_F[:, cols] @ np.linalg.lstsq(d7_F[:, cols], d7_t, rcond=None)[0]; return 1 - r @ r / (d7_t @ d7_t)
d7_pick = []
for _ in range(2): d7_pick.append(max((j for j in range(3) if j not in d7_pick), key=lambda j: d7_r2(d7_pick + [j])))
print("forward selection picks", d7_pick, f"R2 {d7_r2(d7_pick):.3f}; the pair (0, 1) has R2 {d7_r2([0, 1]):.3f}")
assert d7_pick[0] == 2 and d7_r2([0, 1]) > 1 - 1e-9
```

**Exercise 7.9 (hard, a full modelling case).** A service will estimate sale prices of vacant flats between 40 and 110 square metres. You have 12 past sales, with prices in thousands of euros:

| Sale | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Area | 42 | 48 | 55 | 60 | 66 | 72 | 78 | 85 | 92 | 100 | 110 | 230 |
| Rooms | 1 | 2 | 2 | 2 | 3 | 2 | 3 | 3 | 4 | 3 | 4 | 8 |
| Price | 142 | 150 | 181 | 186 | 199 | 232 | 236 | 259 | 268 | 321 | 332 | 380 |

Choose a model, diagnose its fit, decide what to do with sale 12 and defend a validation plan. Try it before reading on.

*Solution.* **Start with the question.** The aim is prediction for ordinary vacant flats. We do not need to explain what one extra room is worth. With 12 rows, only very small models are reasonable. Take three candidates: always predict the mean, a line in area, and a line in area and rooms. List them before looking at any score.

**Fit and diagnose.** With all 12 rows, the two-feature model gives an area coefficient of 1.49 with standard error 1.04, and a rooms coefficient of −5.3 with standard error 28.9. Neither is well determined. Area and rooms have correlation 0.971, so the VIF is 17.4. It is tempting to stop here and blame collinearity.

Now look at the rows. The leverages add up to 3, the number of coefficients, so their average is $3/12=0.25$. Sale 12 has leverage 0.84 and Cook's distance 15.9. The next largest Cook's distance is 0.30. Its residual is −48, which does not look special, since sales 10 and 11 have residuals of about +60. But the prediction for sale 12 from the other rows misses by $-48.5/(1-0.84)\approx-308$, using unrounded values. One row is deciding the fit.

It also explains much of the collinearity. Among the other 11 flats the correlation is 0.877 and the VIF is 4.3. A flat that is far out in both features pulls the two columns into line. Diagnose influential rows before you treat collinearity.

**Decide about the row.** A bad score is not a reason to delete a row. Check the record first. Suppose the file shows that sale 12 was sold with a tenant who had the right to stay, which lowers the price. It is then outside the target for two reasons that do not depend on the fit: the flat was not vacant, and 230 square metres is outside the range the service will handle. Exclude it, write down the rule, and apply the same rule in use: the service must refuse such flats. If the record shows nothing unusual, the row may be telling you that price does not grow in a straight line with area. Report the results with and without it, and do not claim accuracy for large flats.

**Refit on the 11 sales.** The model with area and rooms now gives

```math
\widehat{\mathrm{price}}=14.0+3.51\thinspace\mathrm{area}-16.6\thinspace\mathrm{rooms},
```

with standard errors 0.13 for area and 3.2 for rooms. The negative sign is sensible: at a fixed area, more rooms means smaller rooms. For a flat of 80 square metres with 3 rooms the prediction is 245. The fit on all 12 rows would have said 231.

**Validate.** With 11 rows, one held-out set of two or three flats would mostly measure luck. Leave-one-out cross-validation uses every sale once as a test. The shortcut from Exercise 7.8 gives its errors from a single fit. The root mean squared errors, in thousands of euros, are:

| Model | Leave-one-out error, 11 sales |
|---|---|
| Mean price | 66.7 |
| Area | 9.9 |
| Area and rooms | 5.4 |

The two-feature model has the smaller error on 8 of the 11 flats. Its largest error is 10.9, against 21.7 for the area model. I would choose it, and keep the area model as a simple reference.

**Defend the estimate.** We used the same errors to choose the model and to report its quality, which can flatter the winner. Nested validation removes this: leave out a flat, choose among the three models using only the other ten, then predict the flat. All 11 rounds choose the two-feature model, so the nested error is also 5.4. The check covers only the choice among these three models. We looked at all the prices when we diagnosed the data, and no reuse of the same 11 rows can undo that.

Three limits remain. Eleven sales give a rough error estimate, so do not promise 5.4 on new flats. If two sales came from the same building, leave out whole buildings, or the test flat has a near twin in training. And the service predicts future sales, so the final test should be on sales made after the model was fixed. Report that error next to the area model's.

**What a strong answer shows.** It ties the exclusion to the target population and not to the score, it applies the same rule in use, it repeats every choice inside validation, and it says what 11 rows cannot establish.

**Follow-up.** *"Why not keep all 12 rows and use ridge, since the features are collinear?"* Ridge lowers the variance caused by overlapping features. It does not remove the pull of one unusual row. Here, standardizing the features and using $\lambda=1$ on all 12 rows gives a leave-one-out error of 41.6 on the 11 ordinary flats, close to the 42.9 of least squares.

```python
import numpy as np
c79_X = np.column_stack([[42, 48, 55, 60, 66, 72, 78, 85, 92, 100, 110, 230], [1, 2, 2, 2, 3, 2, 3, 3, 4, 3, 4, 8]]).astype(float)
c79_y = np.array([142, 150, 181, 186, 199, 232, 236, 259, 268, 321, 332, 380.])
def c79_design(X, cols): return np.column_stack([np.ones(len(X))] + [X[:, c] for c in cols])
def c79_loo(X, y, cols):                                           # leave-one-out errors from one fit
    _, h, e, _ = ols_diagnostics(c79_design(X, cols), y); return e / (1 - h)
def c79_rmse(e): return np.sqrt(np.mean(e**2))
for n in (12, 11):
    X, y = c79_X[:n], c79_y[:n]; D = c79_design(X, [0, 1]); b, h, e, cook = ols_diagnostics(D, y)
    se = np.sqrt(e @ e / (n - 3) * np.diag(np.linalg.inv(D.T @ D))); r = np.corrcoef(X.T)[0, 1]
    print(f"{n} rows: coefficients {b.round(2)}, standard errors {se.round(2)}, correlation {r:.3f}, VIF {1 / (1 - r**2):.1f}")
    print(f"   last row: leverage {h[-1]:.2f}, residual {e[-1]:.1f}, left-out error {e[-1] / (1 - h[-1]):.0f}, Cook {cook[-1]:.1f}; next Cook {np.sort(cook)[-2]:.2f}")
    print(f"   prediction for 80 square metres, 3 rooms: {b @ [1, 80, 3]:.0f}")
    if n == 12: print(f"   least squares, error on the 11 ordinary flats: {c79_rmse(c79_loo(X, y, [0, 1])[:11]):.1f}")
c79_models = {"mean": [], "area": [0], "area and rooms": [0, 1]}    # X and y now hold the 11 sales
for name, cols in c79_models.items(): print(f"{name}: leave-one-out error {c79_rmse(c79_loo(X, y, cols)):.1f}")
c79_a, c79_b = c79_loo(X, y, [0]), c79_loo(X, y, [0, 1])
print("two features closer on", (abs(c79_b) < abs(c79_a)).sum(), "of 11; largest errors", abs(c79_a).max().round(1), abs(c79_b).max().round(1))
c79_nested, c79_picks = [], []
for i in range(11):
    Xi, yi = np.delete(X, i, 0), np.delete(y, i)
    pick = min(c79_models, key=lambda m: c79_rmse(c79_loo(Xi, yi, c79_models[m]))); cols = c79_models[pick]
    beta = ols_diagnostics(c79_design(Xi, cols), yi)[0]; c79_picks.append(pick); c79_nested.append(y[i] - (c79_design(X[i:i+1], cols) @ beta)[0])
print("nested choices", set(c79_picks), "nested error", c79_rmse(np.array(c79_nested)).round(1))
def c79_ridge_error(i, lam=1.0):                                   # standardize inside each training fold
    Xi, yi = np.delete(c79_X, i, 0), np.delete(c79_y, i); m, s = Xi.mean(0), Xi.std(0); Z = (Xi - m) / s
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(2), Z.T @ (yi - yi.mean())); return c79_y[i] - yi.mean() - (c79_X[i] - m) / s @ w
print("ridge on 12 rows, error on the 11 ordinary flats", c79_rmse(np.array([c79_ridge_error(i) for i in range(11)])).round(1))
```

## Fundamentals and follow-up

### Linear regression and shrinkage

**Fundamentals.** A linear model through the origin predicts $wx$ at input $x$. One training example has $x=2$ and target $y=4$. Which weight $w$ gives zero squared error?

**Follow-up.** Add a penalty and minimize $(2w-4)^2+4w^2$. Explain why the solution moves toward zero.

### Worked solutions

**Fundamentals.** $w=2$ gives prediction 4. With a nonzero input this is the unique zero-error solution.

**Follow-up.** Differentiating gives $4(2w-4)+8w=16w-16$, zero at $w=1$. The coefficient of $w^2$ in the objective is 8, so the critical point is its unique minimum. A larger magnitude now pays a quadratic penalty. Reducing the weight saves more penalty near the old optimum than it initially costs in residual error.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 notes on linear and logistic regression and generalized linear models ([S01](source:S01)), on regularization and model selection ([S05](source:S05)), and on the perceptron ([S06](source:S06)), together with MIT 6.867 lectures 1 to 5 ([M01](source:M01), [M02](source:M02), [M04](source:M04), [M05](source:M05)), develop this material in course form; lectures 9 and 10 ([M09](source:M09), [M10](source:M10)) cover model-selection criteria. Hastie, Tibshirani, and Friedman, *The Elements of Statistical Learning* (freely available from the authors), chapters 3 and 4, is the standard reference for ridge, lasso, LARS, and LDA; Hastie, Tibshirani, and Wainwright, *Statistical Learning with Sparsity*, covers the lasso in depth. *Patterns, Predictions, and Actions* ([B05](source:B05)) discusses the perceptron and generalization from a modern viewpoint.
