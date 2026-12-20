# Linear models, regularization, and model selection

Suppose you want to predict delivery time from distance. A first model assigns a starting time and adds a fixed number of minutes per kilometre. If the data also include travel time estimated by another service, using both features may improve predictions. It may also make the individual weights hard to interpret if the two measurements almost always move together. Linear regression is small enough to show exactly where this difficulty comes from.

## Linear regression

### The model and the normal equations

Let $N$ be the number of examples and $d$ the number of features. Store the feature values for example $i$ in the column vector $x_i$, its observed response in $y_i$, and its prediction in $\hat y_i=w^\top x_i+b$. Here $w$ contains the feature weights and $b$ is a constant offset. Adding a feature equal to one for every example lets us include the offset as one extra entry of $w$. With that convention, $X$ is the matrix whose row $i$ is $x_i^\top$. The prediction column is $Xw$ and the residual column is $r=y-Xw$.

Least squares minimizes $L(w)=\frac12\lVert r\rVert_2^2$. The factor of one half simplifies the derivative and leaves the minimizers unchanged. To see the condition at a solution, perturb $w$ by a column $v$. The new residual is $r-Xv$, so
$$
L(w+v)-L(w)=-r^\top Xv+\tfrac12\lVert Xv\rVert_2^2.
$$
The first term is linear in $v$, giving gradient $-X^\top r$. At a minimum this must be zero. Conversely, if it is zero, the only term left in the change is a nonnegative square, so $w$ is a global minimum. Written out, the condition is $X^\top Xw=X^\top y$. It also says the residual has zero dot product with every feature column.

If the columns are independent, $X^\top X$ is invertible because its quadratic form at any nonzero vector $v$ is $\lVert Xv\rVert_2^2>0$. This gives the symbolic solution $w=(X^\top X)^{-1}X^\top y$. In computation, QR or the singular value decomposition usually gives a more reliable answer than forming the inverse. In particular, forming $X^\top X$ squares the positive singular values of $X$. It squares their ratio as well, exaggerating the difference between strongly and weakly determined directions.

If two columns are identical, increasing one weight and decreasing the other by the same amount leaves every prediction unchanged. For example, with $X=\begin{bmatrix}1&1\\2&2\end{bmatrix}$ and $y=(3,6)^\top$, every pair with $w_1+w_2=3$ fits exactly. The minimum-length pair is $(1.5,1.5)^\top$: writing the pairs as $(1.5+t,1.5-t)$ gives squared length $4.5+2t^2$. More generally a singular value decomposition computes the minimum-norm solution by retaining only directions with nonzero singular values.

### The probabilistic view

If $y_i=w^\top x_i+\epsilon_i$ with independent $\epsilon_i\sim\mathcal{N}(0,\sigma^2)$, the negative log-likelihood is

$$
-\log p(y\mid X,w)=\frac{1}{2\sigma^2}\sum_i(y_i-w^\top x_i)^2+\frac N2\log(2\pi\sigma^2),
$$

so for any positive noise variance, maximizing the likelihood over the weights is least squares. If the residual sum of squares is positive, maximizing also over the variance gives the mean squared residual. If the residuals are all zero, the likelihood grows without bound as the positive variance approaches zero. Chapter 4 showed the general correspondence between noise models and losses: Laplace noise gives absolute error and estimates the conditional median.

### Assumptions, and which ones matter for what

For the fitted coefficients to be unbiased estimates of a true linear relationship, the model must be correctly specified (the conditional mean is linear in the features used) and the errors must have zero conditional mean given the features (exogeneity; no omitted confounders correlated with the included features). For the textbook standard errors, errors must also be uncorrelated with constant variance; heteroscedasticity leaves the coefficients unbiased but invalidates the usual variance formula, which robust standard errors fix (Chapter 4). Gaussian errors are needed only for exact small-sample $t$ and $F$ tests. For prediction, none of these is required: least squares gives the best linear predictor in mean squared error regardless. Interviewers often ask for "the assumptions of linear regression" without saying for what purpose; the strong answer separates prediction, unbiased estimation, and inference.

### Closed form versus gradient descent

Solving the normal equations by Cholesky costs $O(Nd^2+d^3)$: forming $X^\top X$ costs $Nd^2$, and factoring it $d^3/3$. QR costs $O(Nd^2)$ with better stability. Gradient descent costs $O(Nd)$ per iteration and needs about $\kappa\log(1/\epsilon)$ iterations, where $\kappa$ is the condition number of $X^\top X$ (Chapter 5); stochastic gradient descent processes data in a stream. For moderate $d$, direct methods win; for huge $N$ or $d$, sparse data, or online settings, iterative methods (conjugate gradient, LSQR, SGD) are preferred.

### Feature scaling

To see how scale enters optimization, imagine two centered feature columns that are orthogonal. Their squared lengths are 1 and $10^{12}$. The Hessian $X^\top X$ is diagonal because their dot product is zero. Its eigenvalues are the squared lengths, so their ratio is $10^{12}$. A step small enough to handle the steep direction makes almost no progress along the flat one. This example separates the effect of units from correlation. If the columns are highly correlated, rescaling them to the same length can still leave a poorly determined direction.

Standardization subtracts each feature's training mean and divides by its training standard deviation. For nonconstant features it gives the centered columns equal squared lengths. Unpenalized least squares with an intercept represents the same predictions before and after this change: if a feature $x_j$ becomes $(x_j-\mu_j)/s_j$, replacing its coefficient $w_j$ by $s_jw_j$ contributes $w_jx_j-w_j\mu_j$. Add the removed constants to the intercept. With regularization the problem changes because the penalty now sees coefficients in the new units. Save the means and scales computed on the training data and reuse them for validation and deployment. Computing them again using the validation set lets those observations influence the fitted transformations.

**Practice.** Two centered features are identical and the true fitted coefficient sum is $c$. Among all splits $w_1+w_2=c$, what split does an $\ell_2$ penalty prefer? What does an $\ell_1$ penalty do when $c>0$?

**Solution.** Write $w_1=c/2+t$ and $w_2=c/2-t$. Then $w_1^2+w_2^2=c^2/2+2t^2$, which is smallest at $t=0$. The $\ell_1$ penalty obeys $|w_1|+|w_2|\ge|w_1+w_2|=c$, with equality for every split with both coefficients nonnegative. It does not choose uniquely among those splits. A solver may return a solution with just one nonzero entry, but another split can attain the same penalized objective.

### Basis functions and polynomial regression

A model linear in its parameters can be nonlinear in its inputs. Replacing $x$ by features $\phi(x)=(1,x,x^2,\ldots,x^k)$ gives polynomial regression, still solved by least squares. With $k$ approaching the number of data points, the polynomial interpolates the training data and oscillates wildly between them (Runge's phenomenon), a vivid case of overfitting; the Vandermonde design matrix is also severely ill-conditioned. Splines, radial basis functions, and random Fourier features are better-behaved bases, and kernel methods (Chapter 8) use infinitely many basis functions implicitly.

## Ridge regression

### Definition and closed form

Ridge regression adds an $\ell_2$ penalty:

$$
L(w)=\tfrac12\Vert Xw-y\Vert^2+\tfrac\lambda2\Vert w\Vert^2,\qquad\nabla L=X^\top(Xw-y)+\lambda w=0\ \Longrightarrow\ w_\lambda=(X^\top X+\lambda I)^{-1}X^\top y.
$$

For $\lambda>0$, $X^\top X+\lambda I$ has eigenvalues at least $\lambda$, so it is always invertible, and the objective is strongly convex with a unique minimizer, even when $d>N$.

**MAP interpretation.** With Gaussian noise of variance $\sigma^2$ and a Gaussian prior $w\sim\mathcal{N}(0,\tau^2I)$, the negative log-posterior is $\frac{1}{2\sigma^2}\Vert Xw-y\Vert^2+\frac{1}{2\tau^2}\Vert w\Vert^2$ plus constants, so ridge is the MAP estimate with $\lambda=\sigma^2/\tau^2$. A strong prior (small $\tau$) or noisy data (large $\sigma$) mean more shrinkage. Because the posterior is Gaussian, the MAP estimate is also the posterior mean.

**Spectral view.** Write $X=U\Sigma V^\top$ for the singular value decomposition. The vector $v_i$ is an input direction, $u_i$ its corresponding output direction, and $Xv_i=\sigma_i u_i$ for each positive singular value $\sigma_i$. In particular, $X^\top u_i=\sigma_i v_i$, and $X^\top Xv_i=\sigma_i^2v_i$. The ridge normal equation is $(X^\top X+\lambda I)w=X^\top y$. Taking its dot product with $v_i$ gives $(\sigma_i^2+\lambda)v_i^\top w=\sigma_i u_i^\top y$. If $\sigma_i=0$, the right side is zero because $Xv_i=0$, and $v_i^\top w=0$ for $\lambda>0$. Converting the other coordinates back to the original basis yields
$$
w_\lambda=\sum_{\sigma_i>0}\frac{\sigma_i}{\sigma_i^2+\lambda}(u_i^\top y)v_i,
\qquad
Xw_\lambda=\sum_{\sigma_i>0}\frac{\sigma_i^2}{\sigma_i^2+\lambda}(u_i^\top y)u_i.
$$
The second formula includes an extra $\sigma_i$ from multiplying each weight direction by $X$. It shows exactly what happens to the fitted response: a direction with $\sigma_i^2\gg\lambda$ retains nearly all its least-squares fitted value, while one with $\sigma_i^2\ll\lambda$ is strongly attenuated. The map from observed to fitted responses has eigenvalues $\sigma_i^2/(\sigma_i^2+\lambda)$ in these output directions and zero on the orthogonal complement. Its trace, the sum of those values, is called the effective degrees of freedom. It tends to $\mathrm{rank}(X)$ as $\lambda$ decreases to zero and tends to zero as $\lambda$ grows, for the fits described here with every weight penalized.

### Bias and variance of ridge

Fix the design matrix $X$. Assume $y=Xw^*+\epsilon$, with $\mathbb E[\epsilon\mid X]=0$ and $\operatorname{Cov}(\epsilon\mid X)=\sigma^2 I$. Let $v_i$ be a right singular vector of $X$ and write $s_i$ for its singular value. If $s_i>0$, set $u_i=Xv_i/s_i$, a unit vector in the response space. In this direction the ridge estimator is

$$
v_i^\top\hat w_\lambda
 =\frac{s_i^2}{s_i^2+\lambda}v_i^\top w^*
  +\frac{s_i}{s_i^2+\lambda}u_i^\top\epsilon.
$$

This follows by projecting $(X^\top X+\lambda I)\hat w_\lambda=X^\top y$ onto $v_i$. The noise term has mean zero and variance $\sigma^2s_i^2/(s_i^2+\lambda)^2$. Subtracting $v_i^\top w^*$ from the mean shows that the bias in this direction is $-\lambda v_i^\top w^*/(s_i^2+\lambda)$. If $s_i=0$ and $\lambda>0$, the estimator sets that component to zero. There is no information about it in $y$, so the resulting bias is the negative of its true coefficient.

**Why small shrinkage can help.** Assume full column rank and $\sigma^2>0$. Put $w_i^*=v_i^\top w^*$. The mean squared parameter error in direction $i$ is

$$
\frac{\lambda^2(w_i^*)^2}{(s_i^2+\lambda)^2}
+\frac{\sigma^2s_i^2}{(s_i^2+\lambda)^2}.
$$

The first term has derivative zero at $\lambda=0$ because its numerator is quadratic in $\lambda$. The second has derivative $-2\sigma^2/s_i^4$ there. The sum over all directions therefore decreases for sufficiently small positive $\lambda$. This is a fixed-design result about expected squared parameter error. It establishes the existence of an improving penalty in this setting. Validation assesses the prediction problem and can favor a different value.

**Why the bias is usually not penalized.** If the intercept is unpenalized, adding a fixed constant to all targets can be absorbed by adding that constant to the intercept. Every residual and the slope penalty stay the same. Penalizing the intercept breaks this equivalence and can also change the slopes when features are not centered. For a fixed slope vector $w$, differentiating the loss with respect to the unpenalized intercept gives the condition that the residuals sum to zero. Hence the optimal intercept is $\bar y-\bar x^\top w$. Substituting it leaves the centered targets and features. Fit the slopes on those centered values, then use the intercept formula to move back to the original coordinates.

**Early stopping.** Gradient descent from $w_0=0$ on least squares, stopped after $t$ steps, also shrinks each SVD component: the component along $v_i$ reaches $\big(1-(1-\eta\sigma_i^2)^t\big)$ times its least-squares value, close to 1 for large $\sigma_i$ and close to $t\eta\sigma_i^2$ for small $\sigma_i$. This filter behaves like ridge's $\sigma_i^2/(\sigma_i^2+\lambda)$ with $\lambda\approx1/(\eta t)$. Early stopping is an implicit $\ell_2$ regularizer, and the number of training steps acts as an inverse regularization strength.

## Lasso and sparsity

### The objective

The lasso uses an $\ell_1$ penalty,

$$
L(w)=\tfrac12\Vert Xw-y\Vert^2+\lambda\Vert w\Vert_1,
$$

the MAP estimate under a Laplace prior. It produces exactly sparse solutions: for large enough $\lambda$, many coefficients are exactly zero, so the lasso performs feature selection and estimation together.

### Why $\ell_1$ produces exact zeros

**Geometric view.** The penalized problem is equivalent to minimizing the squared error subject to $\Vert w\Vert_1\le t$ for some $t$. The $\ell_1$ ball is a cross-polytope whose corners lie on the coordinate axes. The elliptical contours of the squared error, expanding from the least-squares solution, typically first touch this ball at a corner or a low-dimensional edge, where some coordinates are exactly zero. The $\ell_2$ ball is round, so the first contact is generically at a point with all coordinates nonzero.

**Analytic view.** Consider one coordinate with an orthonormal design ($X^\top X=I$), where the problem decouples into $\min_w\frac12(w-z)^2+\lambda|w|$ with $z$ the least-squares coefficient. For $w>0$ the derivative $w-z+\lambda$ vanishes at $w=z-\lambda$, valid if $z>\lambda$; for $w<0$, at $w=z+\lambda$, valid if $z<-\lambda$. When $|z|\le\lambda$, neither is valid, and $w=0$ is optimal because the subdifferential of $\lambda|w|$ at zero is the interval $[-\lambda,\lambda]$, which contains $z$. The solution is soft thresholding,

$$
w=\mathrm{sign}(z)\max(|z|-\lambda,0).
$$

Ridge in the same setting gives $w=z/(1+\lambda)$: proportional shrinkage that never reaches zero. The $\ell_1$ penalty's derivative has constant magnitude $\lambda$ however small $w$ is, so it can pull a coefficient all the way to zero and hold it there; the $\ell_2$ penalty's derivative $\lambda w$ vanishes as $w$ shrinks.

### Algorithms and properties

The lasso has no closed form in general. Coordinate descent cycles through coordinates, setting each to the soft-thresholded value of its partial residual correlation, $w_j\leftarrow S_\lambda\big(x_j^\top r_{-j}\big)/\Vert x_j\Vert^2$, where $r_{-j}$ is the residual with feature $j$ removed. It is the method in glmnet and scikit-learn. Proximal gradient methods (ISTA and FISTA, Chapter 5) and the LARS homotopy, which traces the entire piecewise-linear solution path as $\lambda$ decreases, are alternatives. The largest useful penalty is $\lambda_{\max}=\Vert X^\top y\Vert_\infty$, above which all coefficients are zero.

The lasso has two weaknesses. Among a group of highly correlated features, it tends to select one somewhat arbitrarily and drop the others, and its choice can be unstable across bootstrap samples. When $d>N$, it can select at most $N$ features. Its coefficients are also biased toward zero; refitting least squares on the selected features (the relaxed lasso) reduces that bias. Exact recovery of the true support requires conditions on the design (such as the irrepresentable condition) that limit correlation between relevant and irrelevant features.

### Elastic net

The elastic net combines both penalties, $\lambda\big(\alpha\Vert w\Vert_1+\frac{1-\alpha}{2}\Vert w\Vert_2^2\big)$. The $\ell_2$ part makes the objective strongly convex and encourages correlated features to share weight (the grouping effect), while the $\ell_1$ part keeps sparsity. It is the default choice when features are numerous and correlated, as in genomics or text with many related n-grams.

**Ridge, lasso, or elastic net?** Use ridge when many features each contribute a little and stability matters; lasso when a sparse, interpretable model is expected and features are not strongly correlated; elastic net when sparsity is wanted but features come in correlated groups. Choose $\lambda$ (and $\alpha$) by cross-validation.

**The grouping effect, concretely.** Suppose two features are identical, $x_1=x_2$. The lasso's objective depends on $w_1+w_2$ through the fit and on $\lvert w_1\rvert+\lvert w_2\rvert$ through the penalty, which is the same for every split of a fixed sum with equal signs, so the lasso is indifferent and in practice picks one feature arbitrarily (and may switch between them across bootstrap samples, which makes the selected set unstable). Adding $\frac{1-\alpha}{2}(w_1^2+w_2^2)$, which for a fixed sum is minimised by $w_1=w_2$, breaks the tie in favour of sharing the weight equally. More generally, Zou and Hastie (2005) showed that for standardised features with correlation $\rho$, the elastic-net coefficients of two selected features satisfy $\lvert w_1-w_2\rvert\le\frac{\lVert y\rVert_1}{\lambda(1-\alpha)}\sqrt{2(1-\rho)}$ (in their scaling), so highly correlated features receive nearly equal coefficients.

**How it is fitted.** Coordinate descent updates one weight at a time with the others fixed. For standardised features (mean 0, $\frac1n\sum_ix_{ij}^2=1$) and the objective $\frac1{2n}\lVert y-Xw\rVert^2+\lambda(\alpha\lVert w\rVert_1+\frac{1-\alpha}2\lVert w\rVert_2^2)$, the minimiser over $w_j$ is

$$
w_j\leftarrow\frac{S\big(\tfrac1n x_j^\top r^{(j)},\ \lambda\alpha\big)}{1+\lambda(1-\alpha)},\qquad S(z,t)=\mathrm{sign}(z)\max(\lvert z\rvert-t,0),
$$

where $r^{(j)}=y-\sum_{k\ne j}x_kw_k$ is the partial residual. The soft-thresholding operator $S$ produces exact zeros (the $\ell_1$ part) and the denominator shrinks the survivors (the $\ell_2$ part). Fitting a decreasing sequence of $\lambda$ values with warm starts traces the regularisation path cheaply, and cross-validation picks $\lambda$; this is how glmnet and scikit-learn fit lasso and elastic net, and Chapter 7's laboratory implements the lasso version.

## Logistic regression

### From log-odds to the sigmoid

For binary $y\in\lbrace0,1\rbrace$, model the log-odds as linear:

$$
\log\frac{p(y=1\mid x)}{1-p(y=1\mid x)}=w^\top x+b=z.
$$

Solving for $p$: $\frac{p}{1-p}=e^z$, so $p=e^z(1-p)$, $p(1+e^z)=e^z$, and

$$
p(y=1\mid x)=\frac{e^z}{1+e^z}=\frac{1}{1+e^{-z}}=\sigma(z).
$$

The decision boundary $p=\frac12$ is the hyperplane $w^\top x+b=0$; the classifier is linear, and the sigmoid only converts the signed distance into a probability. Increasing feature $x_j$ by one unit adds $w_j$ to the log-odds, multiplying the odds by $e^{w_j}$. It does not multiply the probability by a constant: near $p=0.5$ the probability changes by about $w_j/4$ (the slope of the sigmoid at zero is $\frac14$), and near $p=0$ or $1$ it barely changes.

### Likelihood and gradient

With $p_i=\sigma(w^\top x_i)$, the Bernoulli likelihood is $\prod_ip_i^{y_i}(1-p_i)^{1-y_i}$, and the negative log-likelihood is the binary cross-entropy

$$
L(w)=-\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big].
$$

Using $\partial L/\partial z_i=p_i-y_i$ (Chapter 2) and $\partial z_i/\partial w=x_i$,

$$
\nabla L=\sum_i(p_i-y_i)\thinspace x_i=X^\top(p-y).
$$

This has the same form as the least-squares gradient $X^\top(Xw-y)$, with predictions replaced by probabilities. There is no closed-form minimizer, because $p$ depends nonlinearly on $w$.

### Convexity and Newton's method

Differentiating the gradient again, $\partial p_i/\partial w=p_i(1-p_i)x_i$, so

$$
\nabla^2L=\sum_ip_i(1-p_i)\thinspace x_ix_i^\top=X^\top SX,\qquad S=\mathrm{diag}\big(p_i(1-p_i)\big).
$$

For any vector $v$, $v^\top X^\top SXv=\sum_ip_i(1-p_i)(x_i^\top v)^2\ge0$, so the Hessian is positive semidefinite and the loss is convex: every local minimum is global. The weights $p_i(1-p_i)\le\frac14$ also bound the curvature, so the loss is $\frac14\Vert X\Vert_2^2$-smooth.

Newton's method uses $w\leftarrow w-(X^\top SX)^{-1}X^\top(p-y)$. Rearranged, each step solves a weighted least-squares problem with weights $S$ and "working response" $z=Xw+S^{-1}(y-p)$, which is why it is called iteratively reweighted least squares (IRLS). It typically converges in 5 to 10 iterations for moderate $d$, against hundreds or thousands for gradient descent; for large $d$, L-BFGS or SGD is used instead.

### Why not squared error with a sigmoid?

With $L=\frac12(\sigma(z)-y)^2$, the gradient $(\sigma-y)\sigma(1-\sigma)$ nearly vanishes when the model is confidently wrong ($\sigma\approx1$ while $y=0$), so learning stalls exactly where it is most needed. The squared error composed with the sigmoid is also not convex in $w$. Cross-entropy is the Bernoulli likelihood, its gradient $p-y$ does not saturate, and it is convex.

### Perfect separation

If the classes are linearly separable, scaling a separating $w$ by $c\to\infty$ drives every $p_i$ toward its label and the loss toward zero, but no finite $w$ attains zero: the maximum-likelihood estimate does not exist, and the coefficients diverge during training. Gradient descent converges in direction to the maximum-margin separator (Chapter 5), but probabilities become overconfident and coefficients meaningless. Regularization ($\ell_2$ penalty), early stopping, or Bayesian priors restore a finite solution. Quasi-separation (separation except for a few points) causes the same symptoms for some coefficients, visible as huge coefficients and standard errors.

### Softmax regression

For $K$ classes, $p(y=k\mid x)=\frac{e^{w_k^\top x}}{\sum_je^{w_j^\top x}}$. The model is overparameterized: adding the same vector $c$ to every $w_k$ adds $c^\top x$ to every logit and leaves the probabilities unchanged, so one class's weights can be fixed at zero (with $K=2$ this recovers logistic regression, with $w=w_1-w_0$), or a penalty can pin down the solution. The gradient for class $k$ is $\sum_i(p_{ik}-\mathbf 1[y_i=k])\thinspace x_i$, by the softmax-cross-entropy result of Chapter 2. The loss is convex in the weights.

### Class imbalance

With 1% positives, a classifier that always predicts negative is 99% accurate, and the cross-entropy is dominated by the majority class. Remedies are reweighting (multiplying the loss of class $k$ by $w_k$, often inversely proportional to frequency), resampling (oversampling the minority, undersampling the majority, or synthetic examples such as SMOTE), and choosing a decision threshold other than 0.5. These are not interchangeable. Reweighting by $w_k$ changes the estimated probabilities: a model trained with positives up-weighted by $r$ estimates odds inflated by $r$, so its probabilities must be corrected (divide the odds by $r$) before being used as probabilities. Often the better approach is to train on the natural distribution for calibrated probabilities and choose the threshold from the costs of errors, which Bayesian decision theory gives as follows: if a false positive costs $c_{FP}$ and a false negative $c_{FN}$, predict positive when $p>\frac{c_{FP}}{c_{FP}+c_{FN}}$. A deployment prevalence different from the training prevalence (label shift) also changes the posterior; Bayes' theorem gives the correction, multiplying the odds by the ratio of new to old prior odds (Chapter 11).

## The perceptron

Before logistic regression was standard, Rosenblatt's perceptron learned linear classifiers for labels $y\in\lbrace-1,+1\rbrace$ by a mistake-driven rule: for each example, if $y_iw^\top x_i\le0$, update $w\leftarrow w+y_ix_i$. It is stochastic gradient descent on the loss $\max(0,-y\thinspace w^\top x)$.

**Mistake bound (Novikoff).** Suppose $\Vert x_i\Vert\le R$ and some unit vector $w^\ast$ separates the data with margin $\gamma$: $y_iw^{\ast\top}x_i\ge\gamma$ for all $i$. Then, starting from $w=0$, the perceptron makes at most $(R/\gamma)^2$ mistakes.

*Proof.* Track two quantities after $k$ mistakes. Each update increases the alignment with $w^\ast$ by at least $\gamma$: $w_{k+1}^\top w^\ast=w_k^\top w^\ast+y_ix_i^\top w^\ast\ge w_k^\top w^\ast+\gamma$, so $w_k^\top w^\ast\ge k\gamma$. Each update increases the squared norm by at most $R^2$: $\Vert w_{k+1}\Vert^2=\Vert w_k\Vert^2+2y_iw_k^\top x_i+\Vert x_i\Vert^2\le\Vert w_k\Vert^2+R^2$, because the middle term is nonpositive on a mistake. So $\Vert w_k\Vert\le\sqrt kR$. By Cauchy-Schwarz, $k\gamma\le w_k^\top w^\ast\le\Vert w_k\Vert\le\sqrt kR$, giving $k\le R^2/\gamma^2$. $\square$

The bound is independent of the dimension and the number of examples: what matters is the margin relative to the data's scale. That idea leads directly to the maximum-margin classifiers of Chapter 8. On non-separable data the perceptron never converges; averaging the weight vectors over all steps (the averaged perceptron) gives a stable, well-performing classifier.

## Generalized linear models

Linear and logistic regression are instances of a generalized linear model (GLM): the response comes from an exponential-family distribution (Chapter 3), and a link function $g$ connects its mean to a linear predictor, $g(\mathbb{E}[y\mid x])=w^\top x$. The natural (canonical) link makes the linear predictor equal to the natural parameter, and with it the gradient of the negative log-likelihood always takes the form $X^\top(\mu-y)$, with $\mu$ the predicted mean, and the loss is convex.

The distribution should follow the target. Continuous targets with roughly constant noise suggest a Gaussian with identity link (least squares). Binary targets suggest a Bernoulli with logit link (logistic regression). Counts suggest a Poisson with log link: $\log\mathbb{E}[y\mid x]=w^\top x$, so $\mu=e^{w^\top x}$, and the negative log-likelihood is $\sum_i(\mu_i-y_i\log\mu_i)$, whose gradient is again $X^\top(\mu-y)$; overdispersed counts (variance larger than the mean) call for a negative binomial. Positive, right-skewed continuous targets suggest a gamma or log-normal model. Exposure (counts observed over different durations) enters a Poisson model as an offset $\log t_i$ added to the linear predictor.

**Robust and quantile regression.** The Huber loss is quadratic for residuals below a threshold $\delta$ and linear beyond it, combining least squares' efficiency for small errors with absolute error's robustness to outliers. Quantile regression minimizes the pinball loss and estimates conditional quantiles, which give prediction intervals and are standard in forecasting (Chapter 53).

### Generative versus discriminative classifiers

Logistic regression models $p(y\mid x)$ directly; it is discriminative. A generative classifier models $p(x\mid y)$ and $p(y)$ and applies Bayes' theorem. If the class-conditional densities are Gaussians with a shared covariance $\Sigma$ (linear discriminant analysis), the log-odds are

$$
\log\frac{p(y=1\mid x)}{p(y=0\mid x)}=\log\frac{\pi_1}{\pi_0}-\tfrac12(x-\mu_1)^\top\Sigma^{-1}(x-\mu_1)+\tfrac12(x-\mu_0)^\top\Sigma^{-1}(x-\mu_0),
$$

and the quadratic terms $x^\top\Sigma^{-1}x$ cancel, leaving a function linear in $x$: the posterior is exactly logistic, with $w=\Sigma^{-1}(\mu_1-\mu_0)$. The generative model therefore implies the logistic form, but not conversely. When its assumptions hold, LDA is more efficient and needs fewer samples (Ng and Jordan, 2001, showed it can approach its asymptotic error with $O(\log d)$ examples versus $O(d)$ for logistic regression); when they fail, logistic regression, which assumes less, is asymptotically better. With class-specific covariances the quadratic terms remain (quadratic discriminant analysis). Naive Bayes (Chapter 8) is the generative model with conditionally independent features.

## Model selection

### Parameters, hyperparameters, and three splits

Parameters are fitted by the training algorithm; hyperparameters (regularization strength, polynomial degree, learning rate, architecture) are chosen by the practitioner. Fitting parameters uses the training set; choosing hyperparameters, thresholds, and early-stopping points uses a validation set; the test set is used once, for the final estimate. Every decision informed by a dataset turns it into training data in a weak sense, so a test set consulted repeatedly yields optimistic estimates (Chapter 4).

### Cross-validation

Partition the examples into $K$ folds. For each fold, fit the entire training procedure on the other $K-1$ folds, then predict the held-out examples. Each example is evaluated once. With a per-example loss, averaging the held-out losses over all examples weights them equally. An unweighted average of fold means instead gives each fold equal weight, which differs when fold sizes differ. For a metric such as AUC, decide whether you want a within-fold metric or a metric calculated from pooled held-out predictions. They answer different questions.

Choose splits that match the deployment decision. For rare classes, stratification can keep class proportions comparable across folds. If several records come from the same user or document, place that entity in only one fold when the intended test is generalization to new entities. For forecasting, train on the past and test on later observations, using only inputs that would have been known at the forecast date. Fit preprocessing, feature selection, and target encodings on the training data available in each split. If you also use cross-validation to choose hyperparameters and have no fresh test set, put that selection in an inner split and use the outer folds to evaluate the entire selection procedure.

**One fit for ridge leave-one-out.** Hold the design and the ridge penalty fixed. For row $i$, let $x_i$ be its feature column and $y_i$ its target. With $A=X^\top X+\lambda I$, the all-data fit is $\hat w=A^{-1}X^\top y$. Let $\hat w_{-i}$ be the fit without that row. Its normal equation is $(A-x_ix_i^\top)\hat w_{-i}=X^\top y-x_i y_i$. Subtract it from the full equation to obtain

$$
A(\hat w-\hat w_{-i})=x_i(y_i-x_i^\top\hat w_{-i}).
$$

Write $e_{-i}=y_i-x_i^\top\hat w_{-i}$ for the leave-one-out residual. Multiplying the equation by $x_i^\top A^{-1}$ gives $x_i^\top(\hat w-\hat w_{-i})=H_{ii}e_{-i}$, where $H_{ii}=x_i^\top A^{-1}x_i$ measures the influence of this row's target on its fitted response. The residual from the full fit is then $y_i-x_i^\top\hat w=(1-H_{ii})e_{-i}$. Thus $e_{-i}=(y_i-\hat y_i)/(1-H_{ii})$ when the deleted fit is well defined and $H_{ii}<1$. This shortcut does not account for a preprocessing transform refitted after deletion or for a penalty that changes with fold size.

The following example uses the mean-loss convention $\|Xw-y\|^2/(2n)+\lambda\|w\|^2/2$. Multiplying its stationary equation by $n$ gives $X^\top X+n\lambda I$, so the closed-form solve must use $n\lambda$ where the earlier summed-loss convention used its penalty coefficient. This matters when comparing software that normalizes the training loss differently.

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

### Underfitting, overfitting, and learning curves

Underfitting shows as high training and validation error with a small gap; the model is too simple or too regularized, or the optimization is unfinished. Overfitting shows as low training error and much higher validation error; the model has fitted noise. A learning curve plots both errors against training-set size. If they converge at a high value, more data will not help, and capacity must increase. If a large gap persists, more data, stronger regularization, or data augmentation will help. A validation curve plots both errors against a hyperparameter such as $\lambda$, showing the bias-variance trade-off directly. Chapter 12 explains why very large models can generalize despite interpolating, which complicates the classical U-shaped picture.

### Information criteria

For likelihood-based models, the Akaike information criterion $\mathrm{AIC}=2k-2\ell(\hat\theta)$ and the Bayesian information criterion $\mathrm{BIC}=k\log N-2\ell(\hat\theta)$ penalize the number of parameters $k$. AIC approximates expected out-of-sample log-likelihood and tends to select larger models; BIC approximates the log marginal likelihood and is consistent for the true model if it is among the candidates. They avoid refitting but assume a correctly specified likelihood and a meaningful parameter count, which fails for regularized models and neural networks.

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

Use domain constraints and training-only selection, compare against an appropriate no-selection baseline, and assess stability across resamples. An unstable selected set can coexist with stable predictions when correlated features substitute for each other. Interpret selection stability and predictive performance separately. If inference about a coefficient follows data-dependent selection, ordinary pre-selection p-values need not be valid for that selected coefficient; either reserve confirmation data or use a justified selective-inference procedure.

### Rare classes: sampling changes probabilities and precision

Oversampling, undersampling, class weights, and threshold changes solve different problems. Class-weighted binary log loss with positive weight $w_1$ and negative weight $w_0$ has unrestricted optimum

$$
q(x)=\frac{w_1p(x)}{w_1p(x)+w_0(1-p(x))}.
$$

Differentiate the conditional weighted cross-entropy to obtain this expression. Its odds equal the true odds multiplied by $w_1/w_0$. Thus weighted training does not automatically return calibrated deployment probabilities. If weights are known and the ideal model assumptions hold, invert the odds transformation; with finite models, validate calibration on representative data. Threshold tuning cannot create discrimination absent from the score, but it may be the correct intervention when only the operating cost changed.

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

### Where Akaike's penalty comes from

Model selection by training likelihood always prefers the larger model, because the training log-likelihood is an optimistic estimate of the log-likelihood on new data. Akaike's argument estimates the optimism. Expand the expected log-likelihood around the fitted parameters; to second order, the training log-likelihood exceeds the expected log-likelihood on fresh data by $\tfrac12$ of a quadratic form in $\hat\theta-\theta^\ast$ at the training point and by another $\tfrac12$ at the test point. Each quadratic form has expectation $\mathrm{tr}(A^{-1}B)$ in the notation of Chapter 4's misspecification section, which equals $k$ when the model is correct. The optimism is therefore $k$, and $\mathrm{AIC}=-2\ell(\hat\theta)+2k$ is an estimate of $-2$ times the expected out-of-sample log-likelihood, up to a constant (Akaike 1973). Under misspecification the penalty becomes $\mathrm{tr}(A^{-1}B)$ (Takeuchi's criterion).

The derivation is asymptotic in $n$ with $k$ fixed. For Gaussian linear regression with $k$ coefficients and an estimated noise variance, the optimism under a fixed design can be computed exactly. With residual sum of squares $\mathrm{RSS}\sim\sigma^2\chi^2_{n-k}$ and $\hat\sigma^2=\mathrm{RSS}/n$, the difference between the training and test log-likelihoods is $\tfrac12(\Vert y'-X\hat\beta\Vert^2/\hat\sigma^2-n)$, where $y'$ is a fresh response at the same design. Its expectation is

$$
\frac12\Big(\frac{(n+k)n}{n-k-2}-n\Big)=\frac{n(k+1)}{n-k-2},
$$

using $\mathbb E\Vert y'-X\hat\beta\Vert^2=\sigma^2(n+k)$ and $\mathbb E[1/\hat\sigma^2]=n/(\sigma^2(n-k-2))$. For $k\ll n$ this is $k+1$ (the $k$ coefficients plus the variance), recovering AIC; for $k$ a sizeable fraction of $n$ it is much larger, which is the corrected criterion AICc (Hurvich and Tsai 1989). Mallows' $C_p=\mathrm{RSS}+2\sigma^2\mathrm{df}$ is the same idea for squared error, with $\mathrm{df}=\mathrm{tr}(H)$ for a linear smoother $\hat y=Hy$, and the closed-form leave-one-out residual $e_i/(1-H_{ii})$ (derived from Sherman–Morrison in Chapter 1 and implemented in this chapter's laboratory) estimates the same quantity without $\sigma^2$. BIC replaces $2k$ by $k\log n$ because it approximates the log marginal likelihood (Laplace's approximation), a different target: BIC is consistent for selecting a true finite model, AIC is efficient for prediction when no model is true, and no criterion is both.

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

$$
\frac1nX^\top(y-X\hat w)=\lambda s,\qquad s_j=\mathrm{sign}(\hat w_j)\text{ if }\hat w_j\ne0,\quad s_j\in[-1,1]\text{ if }\hat w_j=0.
$$

Every active feature has residual correlation exactly $\pm\lambda$, and every inactive feature has correlation at most $\lambda$ in absolute value. Three consequences follow. At $\lambda\ge\lambda_{\max}=\Vert X^\top y\Vert_\infty/n$ the solution is zero, which is how a regularisation path is started. As $\lambda$ decreases, the active set changes only when an inactive correlation reaches $\lambda$ or an active coefficient crosses zero, and between those events $\hat w$ is linear in $\lambda$; following those events exactly is the LARS–lasso homotopy (Efron, Hastie, Johnstone and Tibshirani 2004). And the conditions certify a solution computed by any algorithm, which is the practical test of a lasso implementation. The solution is unique when the columns of $X$ are in general position (Tibshirani 2013), which holds with probability one for continuous features but fails for duplicated or perfectly collinear ones, the case of the grouping-effect paragraph above. A further result is useful for model selection: the number of nonzero coefficients is an unbiased estimate of the lasso's degrees of freedom (Zou, Hastie and Tibshirani 2007), so $C_p$ and AIC apply along the path with $\mathrm{df}=|\mathrm{support}|$.

**Prediction and estimation error.** Suppose $y=Xw^\ast+\varepsilon$ with $w^\ast$ supported on $s$ coordinates and Gaussian noise of variance $\sigma^2$, and take $\lambda=2\sigma\sqrt{2\log p/n}$ with standardised columns. *Basic inequality.* Optimality of $\hat w$ against $w^\ast$ gives $\frac1{2n}\Vert X(\hat w-w^\ast)\Vert^2\le\frac1n\varepsilon^\top X(\hat w-w^\ast)+\lambda(\Vert w^\ast\Vert_1-\Vert\hat w\Vert_1)$. The maximal inequality of Chapter 3 shows that $\Vert X^\top\varepsilon/n\Vert_\infty\le\lambda/2$ with high probability, so the noise term is at most $\frac\lambda2\Vert\hat w-w^\ast\Vert_1$. Splitting $\Delta=\hat w-w^\ast$ into its parts on and off the support $S$ then gives $\Vert\Delta_{S^c}\Vert_1\le3\Vert\Delta_S\Vert_1$: the error lies in a cone. If the design satisfies a **restricted eigenvalue** condition, $\Vert X\Delta\Vert^2/n\ge\kappa^2\Vert\Delta\Vert^2$ for all $\Delta$ in that cone, then $\Vert\hat w-w^\ast\Vert_2\le C\sqrt s\lambda/\kappa^2=O\big(\sigma\sqrt{s\log p/n}/\kappa^2\big)$ (Bickel, Ritov and Tsybakov 2009). $\square$ The rate is that of least squares on the true support, $\sigma\sqrt{s/n}$, times the unavoidable price $\sqrt{\log p}$ for not knowing the support. The restricted-eigenvalue condition is much weaker than invertibility of $X^\top X$, which fails whenever $p>n$; random Gaussian designs satisfy it once $n$ is of order $s\log p$.

**Support recovery** is harder than estimation. Exact recovery of the sign pattern requires, in addition to large enough nonzero coefficients, the **irrepresentable condition** $\Vert X_{S^c}^\top X_S(X_S^\top X_S)^{-1}\mathrm{sign}(w^\ast_S)\Vert_\infty<1$ (Zhao and Yu 2006): no inactive feature may be too well explained by the active ones. It is necessary as well as sufficient, so correlated designs defeat the lasso's selection even when its predictions are good, which is the reason for the adaptive lasso, stability selection and refitting. For Gaussian designs with independent columns, Wainwright (2009) showed a sharp threshold: recovery succeeds with high probability when $n>2s\log(p-s)$ times a constant slightly above one and fails below it.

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

When the classes are linearly separable, the logistic loss has no finite minimiser (the separation paragraph above), and gradient descent drives $\Vert w_t\Vert$ to infinity. The direction is not arbitrary. **Theorem (Soudry, Hoffer, Nacson, Gunasekar and Srebro 2018).** For linearly separable data and a small enough constant step, gradient descent on the logistic loss (or any loss with an exponential tail) satisfies $w_t=\hat u\log t+\rho_t$ with $\rho_t$ bounded, where $\hat u$ is the hard-margin SVM solution through the origin. Consequently $w_t/\Vert w_t\Vert\to\hat u/\Vert\hat u\Vert$, and the angle between them decays only like $1/\log t$.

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

**Exercise 7.T2.** A model with 80 parameters is fitted by maximum likelihood to 300 examples and compared by AIC with a 20-parameter model. Is the comparison trustworthy? **Solution.** Not at face value. For Gaussian regression the exact optimism is $n(k+1)/(n-k-2)$, which for $k=80$, $n=300$ is about 111 rather than AIC's 81, so AIC under-penalises the larger model by about 30 log-likelihood units. Use AICc or cross-validation; under misspecification the penalty is $\mathrm{tr}(A^{-1}B)$ in any case.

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

Use the objective $L(w,b)=\|Xw+b\mathbf1-y\|_2^2/(2n)+\lambda\|w\|_2^2/2$. Here $n$ counts the training rows, $w$ contains one coefficient per column, and $b$ is an unpenalized intercept. Setting the derivative for $b$ to zero gives $b=\bar y-\bar x^\top w$. Therefore the closed-form fit can center both $X$ and $y$, solve $(X_c^\top X_c+n\lambda I)w=X_c^\top y_c$, then recover $b$. The factor $n$ appears because the squared-error term is an average. With a summed squared loss, the same written value of $\lambda$ corresponds to a different regularization strength.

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

## Interview questions with model answers

**"Derive the normal equations, and say how you would actually solve least squares."** Set the gradient $X^\top(Xw-y)$ to zero; geometrically, the residual must be orthogonal to the column space. Solve with QR or `lstsq`, or Cholesky on $X^\top X+\lambda I$ if regularized, never with an explicit inverse, because forming $X^\top X$ squares the condition number.

**"Why does the lasso give sparse solutions and ridge does not?"** The $\ell_1$ penalty's subgradient at zero is an interval, so a coefficient whose data correlation is weaker than $\lambda$ stays exactly at zero (soft thresholding); geometrically, the $\ell_1$ ball has corners on the axes. The $\ell_2$ penalty's gradient vanishes at zero, so it only shrinks proportionally.

**"Why is logistic regression trained with cross-entropy rather than MSE?"** Cross-entropy is the Bernoulli negative log-likelihood, it is convex in the weights, and its gradient $p-y$ does not vanish when the model is confidently wrong; MSE through a sigmoid is nonconvex and saturates.

**"What happens to logistic regression on linearly separable data?"** The maximum-likelihood estimate does not exist; the weights grow without bound and the probabilities go to 0 or 1. Regularize or stop early; gradient descent converges in direction to the max-margin separator.

**"How do you interpret a logistic-regression coefficient of 0.7?"** A one-unit increase in that feature, holding others fixed, multiplies the odds by $e^{0.7}\approx2.0$; the effect on the probability depends on the baseline probability.

**"Your training error is low and validation error high. What do you do?"** Confirm there is no leakage or bug and that the split matches deployment; then regularize (stronger penalty, early stopping, augmentation), reduce capacity, or get more data, guided by learning curves.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Linear models are the most common setting for "breadth" questions in applied-scientist loops, because they let an interviewer test regularization, probability, and evaluation in a few minutes. The difficulty is in the follow-ups, which these answers anticipate.

**Q1 (math). "Derive the bias–variance decomposition of the expected squared error."** Let $y=f(x)+\varepsilon$ with $\mathbb{E}[\varepsilon]=0$ and $\mathrm{Var}(\varepsilon)=\sigma^2$, and let $\hat f$ be trained on a random dataset $D$ independent of the test noise. At a fixed $x$, write $\bar f(x)=\mathbb{E}_D[\hat f(x)]$. Then $y-\hat f=(f-\bar f)+(\bar f-\hat f)+\varepsilon$. Squaring and taking expectations over $D$ and $\varepsilon$, all cross terms vanish: $\mathbb{E}[\varepsilon]=0$ with $\varepsilon$ independent of $D$, and $\mathbb{E}_D[\bar f-\hat f]=0$ with $f-\bar f$ fixed. So $\mathbb{E}[(y-\hat f(x))^2]=(f(x)-\bar f(x))^2+\mathrm{Var}_D(\hat f(x))+\sigma^2$: squared bias, variance, and irreducible noise. For ridge regression with a growing penalty, the bias increases and the variance decreases. Two follow-ups are common. The decomposition is exact only for squared error; for 0–1 loss there is no clean additive version. And the classical U-shaped picture is not the whole story for overparameterized models, whose variance can fall again past the interpolation threshold (double descent, Chapter 12).

**Q2 (math). "For an orthonormal design, derive the ridge and lasso solutions."** With $X^\top X=I$, the least-squares solution is $\hat\beta^{\text{OLS}}=X^\top y$, and the objective $\tfrac12\Vert y-X\beta\Vert^2$ equals $\tfrac12\Vert\beta-\hat\beta^{\text{OLS}}\Vert^2$ plus a constant, so the problem separates into one-dimensional problems. Ridge, $\tfrac12(\beta_j-b_j)^2+\tfrac\lambda2\beta_j^2$, gives $\beta_j=b_j/(1+\lambda)$: every coefficient is shrunk by the same factor and none becomes zero. Lasso, $\tfrac12(\beta_j-b_j)^2+\lambda\vert\beta_j\vert$, has subgradient optimality condition $0\in\beta_j-b_j+\lambda\thinspace\partial\vert\beta_j\vert$, whose solution is soft thresholding, $\beta_j=\mathrm{sign}(b_j)\max(\vert b_j\vert-\lambda,0)$: coefficients smaller than $\lambda$ in magnitude become exactly zero and the rest move towards zero by $\lambda$. Best-subset selection with an $\ell_0$ penalty gives hard thresholding instead. Soft thresholding is the proximal operator of the $\ell_1$ norm, which is why lasso is solved by coordinate descent or proximal gradient methods (ISTA, FISTA) rather than in closed form.

**Q3 (depth). "You duplicate a feature column. What happens to OLS, ridge, and lasso?"** OLS: the design becomes rank-deficient, $X^\top X$ is singular, and the solution is not unique; any split of the original coefficient $\beta$ into $\beta_a+\beta_b=\beta$ fits equally well, and the minimum-norm solution splits it equally. Ridge: the penalty $\beta_a^2+\beta_b^2$ subject to $\beta_a+\beta_b$ fixed is minimized by the equal split, so ridge gives each copy half of the weight, and the effective penalty on the original feature is halved; the fitted values change slightly because of that. Lasso: the penalty $\vert\beta_a\vert+\vert\beta_b\vert$ is the same for every split with equal signs, so a nonzero optimal combined coefficient can be split among the copies in more than one way. If the combined coefficient is zero, the minimum-penalty split is zero on both copies. This is the motivation for the elastic net, whose quadratic term restores uniqueness and the grouping effect (correlated features get similar coefficients). The same reasoning applies to nearly duplicated features, which are common after one-hot encoding with a full set of dummies plus an intercept.

**Q4 (stats). "You duplicate every row of the training set. What happens to the coefficients and to their reported standard errors?"** The OLS coefficients do not change, since $X^\top X$ and $X^\top y$ both double. The reported standard errors shrink by a factor of $\sqrt2$ (slightly more because the residual degrees of freedom also grow), because the formula $\hat\sigma^2(X^\top X)^{-1}$ assumes independent observations. They are wrong: no new information was added. The same error occurs in practice when the same user appears many times, when data are augmented and then treated as independent for inference, or when overlapping time windows are used as separate examples. The fix is to cluster standard errors by the true independent unit or to resample that unit in a bootstrap (Chapter 4, Q6). With regularization, duplicating rows is equivalent to halving the penalty strength, because the data term doubles and the penalty does not.

**Q5 (depth). "You train logistic regression on a dataset undersampled to 50/50 positives and negatives, but the true positive rate is 1%. How do you fix the predicted probabilities?"** If negatives are kept with probability $r$ and all positives kept, Bayes' rule shows that the odds in the sampled data are the true odds divided by $r$: $\mathrm{odds}_{\text{sample}}(x)=\mathrm{odds}_{\text{true}}(x)/r$. For logistic regression this is a pure intercept shift: subtract $-\log r$, that is, add $\log r$ to the logit. Here, keeping 1% of negatives makes the training set roughly balanced, and the correction adds $\log0.01\approx-4.6$ to the logit. In the laboratory, with a true intercept of $-5$ and 2% of negatives kept, the fitted intercept is $-1.10$ and the corrected one $-5.01$, while the slope is estimated correctly without any correction. Alternatively, weight the negatives by $1/r$ in the loss. The slopes are consistent without correction if the model is well specified. The same argument applies to any probabilistic classifier: for a calibrated model, the posterior can be corrected for a known change of class prior by $p'\propto p\thinspace\pi'_k/\pi_k$, renormalized (Chapter 63's laboratory does this for a prevalence shift). Ranking metrics such as AUC are unaffected by the correction, but thresholds and expected-cost decisions are.

**Q6 (stats). "Can $R^2$ be negative? Does adding a feature ever reduce it?"** On the training data with an intercept, OLS $R^2=1-\mathrm{RSS}/\mathrm{TSS}$ lies in $[0,1]$, and adding a feature can never decrease it, because the larger model can set the new coefficient to zero. This is why adjusted $R^2$, $1-(1-R^2)(n-1)/(n-d-1)$, or cross-validated error is used for model comparison. On held-out data, $R^2$ is negative whenever the model predicts worse than the constant equal to the test mean, which happens with overfitting, distribution shift, or a model fitted without an intercept. Without an intercept, even training $R^2$ as usually computed can be negative or misleading. Interviewers also ask what $R^2$ does not tell you: it says nothing about whether the relationship is causal, whether residuals are structured (plot them), or whether the error is acceptable in the units that matter.

**Q7 (stats). "The residual variance of your regression grows with the fitted value. Is OLS still valid?"** The coefficient estimates remain unbiased under heteroscedasticity, as long as the mean is correctly specified, but they are no longer the most efficient linear unbiased estimates, and the usual standard errors are wrong, typically too small where variance is large. Remedies: heteroscedasticity-robust (Huber–White, "sandwich") standard errors, $(X^\top X)^{-1}X^\top\mathrm{diag}(\hat e_i^2)X(X^\top X)^{-1}$, which keep the OLS estimate and fix inference; weighted least squares with weights inversely proportional to the variance, which improves efficiency if the variance model is right; or a transformation such as the logarithm when the noise is multiplicative. For counts, a Poisson or negative-binomial GLM models the mean–variance relation directly (Q8). For prediction intervals, which is often what the business needs, the variance must be modelled explicitly, for instance with quantile regression (Q9).

**Q8 (breadth). "What is a generalized linear model, and why is Poisson regression fitted on the log scale?"** A GLM has three parts: a distribution from the exponential family for $y$ given $x$, a linear predictor $\eta=x^\top\beta$, and a link $g$ with $g(\mathbb{E}[y\mid x])=\eta$. Linear regression uses a Gaussian with identity link; logistic regression a Bernoulli with logit link; Poisson regression a Poisson with log link, so $\mathbb{E}[y\mid x]=e^{x^\top\beta}$, which is positive and makes effects multiplicative: a unit increase in $x_j$ multiplies the expected count by $e^{\beta_j}$. The canonical link of each family makes the log-likelihood concave in $\beta$ and the gradient equal to $X^\top(y-\mu)$, the same form as in logistic regression, and Newton's method becomes iteratively reweighted least squares. Exposure, such as the number of days observed, enters as an offset $\log t_i$ with coefficient fixed to one. If the variance exceeds the mean (overdispersion), the Poisson standard errors are too small, and a negative-binomial model or quasi-Poisson correction is needed.

**Q9 (math). "Which loss do you minimize to predict the median? The 90th percentile?"** For a constant prediction $c$, $\mathbb{E}\vert y-c\vert$ has derivative $P(y<c)-P(y>c)$, which is zero when $c$ is a median, so absolute error targets the median while squared error targets the mean. The pinball (quantile) loss $\rho_\tau(u)=u(\tau-\mathbb{1}[u<0])$ with $u=y-c$ has derivative $-\tau P(y>c)+(1-\tau)P(y<c)$, zero when $P(y<c)=\tau$, so it targets the $\tau$-quantile; $\tau=0.9$ gives the 90th percentile. Quantile regression fits $x^\top\beta_\tau$ with this loss, as a linear program, and fitting several $\tau$ gives prediction intervals without assuming a noise distribution. Huber's loss, quadratic for small residuals and linear for large ones, is the compromise between mean efficiency and robustness to outliers. The interview trap is to claim that MAE is "more robust" without saying that it also estimates a different quantity when the noise is skewed.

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
