# Kernels, support vector machines, nearest neighbours, and naive Bayes

Suppose you must classify a new example using a set of labeled examples. One approach is to draw a boundary and leave as much room as possible between that boundary and the nearest training points. Another is to look up similar examples and use their labels. A third is to ask how likely the observed features would be under each class. These lead to support vector machines, nearest neighbours, and naive Bayes. Each starts with a different question about what the data can tell us.

## Maximum-margin classification

### Distance to a hyperplane

A linear classifier with labels $y\in\lbrace-1,+1\rbrace$ predicts $\mathrm{sign}(w^\top x+b)$. The decision boundary is the hyperplane $\lbrace x:w^\top x+b=0\rbrace$, where $w\ne0$ is perpendicular to the boundary. The signed distance from a point $x$ to this hyperplane is

```math
\frac{w^\top x+b}{\Vert w\Vert}.
```

To see this, write $x=x_\perp+r\frac{w}{\Vert w\Vert}$ where $x_\perp$ is the orthogonal projection of $x$ onto the hyperplane and $r$ is the signed distance. Since $w^\top x_\perp+b=0$, applying $w^\top(\cdot)+b$ to both sides gives $w^\top x+b=r\Vert w\Vert$.

The functional margin of an example is $y_i(w^\top x_i+b)$, positive when it is classified correctly. It is not a meaningful measure of confidence by itself, because scaling $(w,b)$ by $c>0$ multiplies it by $c$ without changing the classifier. The geometric margin $y_i(w^\top x_i+b)/\Vert w\Vert$ is invariant to this scaling: it is the actual distance of a correctly classified point from the boundary.

### The hard-margin SVM

For linearly separable data, the maximum-margin classifier chooses the hyperplane that maximizes the smallest geometric margin. Because of the scaling freedom, we may fix the functional margin of the closest points to 1, $\min_iy_i(w^\top x_i+b)=1$; the geometric margin is then $1/\Vert w\Vert$, and maximizing it is minimizing $\Vert w\Vert$, or more conveniently $\frac12\Vert w\Vert^2$:

```math
\min_{w,b}\ \tfrac12\Vert w\Vert^2\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1,\ \ i=1,\ldots,N.
```

Assume the training set includes both classes. The feasible set is convex because each constraint is linear in $(w,b)$. The squared norm is strictly convex in $w$, so two optima cannot have different weight vectors: averaging them would stay feasible and yield a smaller squared norm. To see why the intercept is unique, fix the optimal $w$. Let $u$ be the smallest $w^\top x_i$ among positive points, and let $v$ be the largest among negative points. The allowable intercepts satisfy $1-u\le b\le -1-v$. If this interval had positive length, then $u-v>2$. Center the boundary between the two extremes and scale both the centered intercept and $w$ by $2/(u-v)$. The scaled pair is still feasible, since the closest points now have functional margin exactly one. Its weight has smaller norm, a contradiction. So the endpoints coincide at the optimum, fixing $b$. The full width of the margin, from one class's closest points to the other's, is $2/\Vert w\Vert$. The perceptron's mistake bound $(R/\gamma)^2$ from Chapter 7 already suggested that a large margin $\gamma$ makes learning easier; margin-based generalization bounds formalize this (Chapter 12).

### The dual problem

Introduce multipliers $\alpha_i\ge0$ for the constraints:

```math
\mathcal{L}(w,b,\alpha)=\tfrac12\Vert w\Vert^2-\sum_i\alpha_i\big[y_i(w^\top x_i+b)-1\big].
```

Minimize over $w$ and $b$ by setting derivatives to zero:

```math
\frac{\partial\mathcal{L}}{\partial w}=w-\sum_i\alpha_iy_ix_i=0\ \Longrightarrow\ w=\sum_i\alpha_iy_ix_i,\qquad\frac{\partial\mathcal{L}}{\partial b}=-\sum_i\alpha_iy_i=0.
```

Substitute $w$ back. The first term becomes $\frac12\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^\top x_j$; the term $-\sum_i\alpha_iy_iw^\top x_i$ becomes $-\sum_{i,j}\alpha_i\alpha_jy_iy_jx_i^\top x_j$; the term with $b$ vanishes by the second condition; and $+\sum_i\alpha_i$ remains. The dual problem is

```math
\max_\alpha\ \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_jy_iy_j\thinspace x_i^\top x_j\quad\text{subject to}\quad\alpha_i\ge0,\ \ \sum_i\alpha_iy_i=0.
```

Strong duality holds (the problem is convex and, for separable data, strictly feasible), so solving the dual solves the primal.

Two observations make the dual central. First, the data appear only through inner products $x_i^\top x_j$, which is what makes kernels possible. Second, complementary slackness, $\alpha_i[y_i(w^\top x_i+b)-1]=0$, means $\alpha_i>0$ only for points exactly on the margin. These are the support vectors. The solution $w=\sum_i\alpha_iy_ix_i$ depends only on them: removing any other training point leaves the classifier unchanged. The bias is recovered from any support vector $s$ as $b=y_s-w^\top x_s$, usually averaged over all support vectors for numerical stability. Prediction is $\mathrm{sign}\big(\sum_i\alpha_iy_ix_i^\top x+b\big)$, a sum over support vectors only.

The hard-margin SVM is fragile. It has no solution for non-separable data, and a single outlier near the other class can move the boundary drastically, because the optimum is determined by the few closest points.

### The soft-margin SVM

Introduce slack variables $\xi_i\ge0$ that let points violate the margin at a cost:

```math
\min_{w,b,\xi}\ \tfrac12\Vert w\Vert^2+C\sum_i\xi_i\quad\text{subject to}\quad y_i(w^\top x_i+b)\ge1-\xi_i,\ \ \xi_i\ge0.
```

At the optimum the slack is as small as the constraint allows. A slack strictly between zero and one means the point falls within its margin but still has the correct sign. Slack equal to one puts the point on the decision boundary. Slack larger than one gives the wrong sign. The constant $C$ trades margin width against violations: large $C$ approaches the hard margin and risks overfitting, small $C$ tolerates violations and gives a wider, smoother boundary. Repeating the Lagrangian derivation with an extra multiplier $\mu_i\ge0$ for $\xi_i\ge0$ adds the condition $C-\alpha_i-\mu_i=0$, so the dual is unchanged except for the box constraint

```math
0\le\alpha_i\le C.
```

The stationarity and slackness conditions tell us where nonzero multipliers can occur. If $y_if(x_i)>1$, then $\xi_i=0$ and the margin constraint is strict. Its multiplier $\alpha_i$ must be zero. If $y_if(x_i)<1$, the optimal $\xi_i$ is positive, so the multiplier $\mu_i$ of its nonnegativity constraint is zero. Then $C-\alpha_i-\mu_i=0$ gives $\alpha_i=C$. If $0< \alpha_i< C$, both slackness equations force $y_if(x_i)=1$ and $\xi_i=0$. A point exactly on the margin can also have an endpoint multiplier in a degenerate case. Support vectors in the dual expansion are the points with $\alpha_i>0$.

For example, consider one positive point at $x=3$ and one negative point at $x=1$. The hard-margin constraints are $3w+b\ge1$ and $w+b\le-1$. Subtract them to get $2w\ge2$. The smallest feasible norm is obtained at $w=1$. Both inequalities then force $b=-2$. The boundary is $x=2$, and each training point has geometric distance one from it. Multiplying $w$ and $b$ by five leaves these distances unchanged, even though each raw decision score is five times larger.

### Hinge loss and the regularization view

At the optimum each slack equals $\xi_i=\max(0,1-y_i(w^\top x_i+b))$: it is zero when the constraint holds and otherwise as small as allowed. Substituting it eliminates the constraints:

```math
\min_{w,b}\ \frac{\lambda}{2}\Vert w\Vert^2+\frac1N\sum_i\max\big(0,\thinspace 1-y_if(x_i)\big),\qquad f(x)=w^\top x+b,\quad\lambda=\frac{1}{NC}.
```

The soft-margin SVM is $\ell_2$-regularized empirical risk minimization with the hinge loss. Compare the losses as functions of the margin $m=yf(x)$. The 0-1 loss is $\mathbf 1[m\le0]$, nonconvex and discontinuous. The hinge loss $\max(0,1-m)$ is a convex upper bound that is exactly zero for $m\ge1$: confidently correct points contribute nothing, which is the source of sparsity in support vectors. The logistic loss $\log(1+e^{-m})$ is a smooth convex upper bound (up to a factor $1/\log2$) that is never exactly zero, so every point influences the solution. Both grow linearly for large negative margins, which makes them more robust to outliers than the exponential loss of AdaBoost or the squared loss.

The hinge loss has a bend at $m=1$. For a training row, use the gradient $-y_ix_i$ when $y_if(x_i)<1$, and zero when $y_if(x_i)>1$. At equality, either endpoint or any point between them is a valid subgradient, a slope of a line supporting the convex loss. The laboratory chooses zero. The derivative of the complete objective also includes $\lambda w$ from the weight penalty.

### Solving SVMs in practice

General quadratic-programming solvers scale poorly with $N$. Sequential minimal optimization (SMO) solves the dual by repeatedly optimizing two multipliers at a time, the smallest subproblem that respects $\sum_i\alpha_iy_i=0$, which has a closed-form solution; LIBSVM uses it. Linear SVMs on large sparse data (text) are solved in the primal by coordinate descent or stochastic subgradient methods (LIBLINEAR, Pegasos) in time linear in the number of nonzeros. Kernel SVMs need the $N\times N$ kernel matrix, costing $O(N^2)$ memory and roughly $O(N^2)$ to $O(N^3)$ time, which limits them to perhaps $10^5$ examples without approximation.

**Multiclass and probabilities.** SVMs are binary. One-versus-rest trains $K$ classifiers, each separating one class from the others, and predicts the class with the largest score; one-versus-one trains $\binom K2$ pairwise classifiers and votes. SVM scores are not probabilities; Platt scaling fits a logistic function $\sigma(af(x)+b)$ to held-out scores (Chapter 11).

**Support vector regression** uses the $\epsilon$-insensitive loss $\max(0,|y-f(x)|-\epsilon)$: errors within a tube of width $\epsilon$ cost nothing, so only points on or outside the tube become support vectors.

### SVM versus logistic regression

Both are linear classifiers trained with convex surrogate losses and $\ell_2$ regularization, and with kernels both can be nonlinear. Their differences follow from their losses. Logistic regression produces probabilities and uses every point; the SVM produces margins, depends only on support vectors, and has sparse dual solutions, which makes kernelized prediction cheaper. With well-separated classes the SVM's boundary is determined by the margin, while logistic regression's weights would grow without bound unless regularized. In practice, with tuned regularization, their accuracy is usually similar, and the choice depends on whether calibrated probabilities, sparsity in the dual, or kernel efficiency matters.

## Kernels

### The kernel trick

Map inputs into a feature space with $\phi:\mathcal{X}\to\mathcal{H}$ and fit a linear model there. The dual SVM, and every algorithm whose computations involve data only through inner products, needs only

```math
k(x,x')=\langle\phi(x),\phi(x')\rangle,
```

never $\phi$ itself. A kernel is a function that computes an inner product in some feature space, possibly without ever constructing it. Then $f(x)=\sum_i\alpha_iy_ik(x_i,x)+b$.

**Polynomial kernel example.** For $x\in\mathbb{R}^2$ and $k(x,z)=(x^\top z)^2$,

```math
(x_1z_1+x_2z_2)^2=x_1^2z_1^2+2x_1x_2z_1z_2+x_2^2z_2^2=\phi(x)^\top\phi(z),\qquad\phi(x)=(x_1^2,\ \sqrt2x_1x_2,\ x_2^2).
```

The kernel costs one dot product and a square, while $\phi$ has three coordinates. For $k(x,z)=(x^\top z+c)^p$ with $c>0$ and positive integer $p$, the implicit feature space contains all monomials up to degree $p$, $\binom{d+p}{p}$ of them; for $d=1000$ and $p=3$ that is about $1.7\times10^8$, while the kernel costs $O(d)$.

**The Gaussian (RBF) kernel**, $k(x,z)=\exp(-\gamma\Vert x-z\Vert^2)$, corresponds to an infinite-dimensional feature space: expanding $e^{2\gamma x^\top z}$ as a power series gives all polynomial degrees, weighted by $\frac{(2\gamma)^p}{p!}$. The parameter $\gamma=1/(2\ell^2)$ sets a length scale $\ell$. Large $\gamma$ makes the kernel decay quickly, so each training point influences only a tiny neighbourhood; the decision function becomes a sum of narrow bumps that can fit any labelling, and with large $C$ it overfits. Small $\gamma$ makes the kernel nearly constant over a bounded data set. In a Taylor expansion the first varying terms are proportional to $-\gamma\lVert x-z\rVert^2$. Whether they produce a useful classifier depends on the fitted coefficients and regularization. $\gamma$ and $C$ are tuned jointly, on a logarithmic grid, after standardizing features (the kernel depends on raw distances).

The Laplacian kernel $e^{-\gamma\Vert x-z\Vert_1}$, the Matérn family (Chapter 55), string kernels counting shared substrings, and graph kernels counting shared walks or subtree patterns (Chapter 49) extend the idea to other structures.

### Valid kernels

A function $k$ is a valid (positive semidefinite, or Mercer) kernel if and only if, for every finite set of points, the Gram matrix $K_{ij}=k(x_i,x_j)$ is symmetric positive semidefinite. If $k(x,z)=\langle\phi(x),\phi(z)\rangle$ for feature vectors $\phi(x)$ and $\phi(z)$, let $c_i$ weight the feature of example $x_i$. Expanding the squared norm of their weighted sum gives $c^\top Kc=\lVert\sum_i c_i\phi(x_i)\rVert^2\ge0$. This is precisely positive semidefiniteness, which means the quadratic form is nonnegative for every coefficient vector $c$.

For the converse, begin with finite formal sums of symbols $e_x$, one for each input $x$. Define the pairing of two symbols as $\langle e_x,e_z\rangle=k(x,z)$ and extend by bilinearity. The Gram condition gives nonnegative squared length for every finite sum. If a sum $u$ has length zero, then its pairing with every sum $v$ is zero: otherwise the squared length of $v+tu$ could become negative for a real number $t$ of sufficiently large magnitude and opposite sign. Identify sums that differ by a zero-length element, then complete the resulting inner-product space so Cauchy sequences have limits. Taking the feature $\phi(x)$ to be the class of $e_x$ now realizes the desired kernel. A function that is not PSD, such as the sigmoid "kernel" $\tanh(ax^\top z+c)$ for most parameter values, can make the dual nonconvex.

Valid kernels can be built from others. If $k_1,k_2$ are kernels, so are $ck_1$ for $c\ge0$, $k_1+k_2$, $k_1k_2$ (the Schur product theorem: the elementwise product of PSD matrices is PSD), $f(x)k_1(x,z)f(z)$ for any function $f$, $\exp(k_1)$ (a limit of polynomials with nonnegative coefficients), and $k_1(\psi(x),\psi(z))$ for any map $\psi$. The RBF kernel follows: $e^{-\gamma\Vert x-z\Vert^2}=e^{-\gamma\Vert x\Vert^2}e^{2\gamma x^\top z}e^{-\gamma\Vert z\Vert^2}$, an exponential of a linear kernel wrapped by $f(x)=e^{-\gamma\Vert x\Vert^2}$.

### Reproducing kernel Hilbert spaces and the representer theorem

Fix an input $x$ and think of $k(x,\cdot)$ as the function that returns $k(x,z)$ when given $z$. Take finite weighted sums of those functions. Give two functions built from single inputs the inner product $\langle k(x,\cdot),k(z,\cdot)\rangle=k(x,z)$, then extend that rule linearly to sums. The Gram-matrix condition above guarantees each sum has a nonnegative squared norm. Identify any zero-length differences and close the space by including the limits of sequences that converge in this norm. The resulting space is the **reproducing kernel Hilbert space**, written $\mathcal H_k$.

The term “reproducing” refers to evaluation. If $f(\cdot)=\sum_i\beta_i k(x_i,\cdot)$, taking its inner product with $k(x,\cdot)$ gives $\sum_i\beta_i k(x_i,x)=f(x)$. The same identity extends to the closure. The norm $\Vert f\Vert_{\mathcal H_k}$ measures how expensive a function is under this kernel. For the RBF kernel, high-frequency behavior is expensive.

**Representer theorem.** Suppose a minimizer exists and the norm penalty has $\lambda>0$. Then every minimizer of $\sum_i\ell(y_i,f(x_i))+\lambda\Vert f\Vert_{\mathcal{H}}^2$ has the form $f(x)=\sum_{i=1}^N\beta_ik(x_i,x)$. The same proof works for a penalty that is any strictly increasing function of the norm.

*Proof.* Decompose any $f=f_\parallel+f_\perp$, where $f_\parallel$ lies in the span of $\lbrace k(x_i,\cdot)\rbrace$ and $f_\perp$ is orthogonal to it. By the reproducing property, $f(x_i)=\langle f_\parallel+f_\perp,k(x_i,\cdot)\rangle=f_\parallel(x_i)$, so the loss depends only on $f_\parallel$. Meanwhile $\Vert f\Vert^2=\Vert f_\parallel\Vert^2+\Vert f_\perp\Vert^2$, so any nonzero $f_\perp$ increases the penalty without changing the loss. The minimizer therefore has $f_\perp=0$. $\square$

An optimization over an infinite-dimensional function space reduces to $N$ coefficients. The SVM dual, kernel ridge regression, Gaussian-process posterior means (Chapter 55), and kernel PCA (Chapter 10) are all consequences.

### Kernel ridge regression

Let $y\in\mathbb R^N$ contain the observed targets and let $K_{ij}=k(x_i,x_j)$ be the Gram matrix. We want a smooth-enough function that fits those targets. Here smoothness is measured by the kernel norm, so use the loss $\sum_{i=1}^N(y_i-f(x_i))^2+\lambda\Vert f\Vert_{\mathcal H_k}^2$ with $\lambda>0$.

By the representer argument, a minimizer can be written as $f(x)=\sum_j\beta_j k(x_j,x)$. Its fitted values at the training inputs form the column $K\beta$. Expanding the norm of the sum of kernel functions gives $\Vert f\Vert_{\mathcal H_k}^2=\sum_{i,j}\beta_i\beta_j k(x_i,x_j)=\beta^\top K\beta$. Differentiating the resulting objective with respect to the coefficient column gives

```math
2K(K\beta-y)+2\lambda K\beta=2K\big[(K+\lambda I)\beta-y\big].
```

Since $K$ is positive semidefinite and $\lambda>0$, $K+\lambda I$ is positive definite. Solving $(K+\lambda I)\beta=y$ therefore gives a stationary point, and the coefficient objective is convex. If $K$ is singular, other coefficient vectors can solve the stationary equation. Their difference lies in the null space of $K$. A difference $z$ in that null space represents the zero function, because its squared kernel norm is $z^\top Kz=0$. Thus the fitted function is unique even if its coefficient representation is redundant.

**Quick exercise.** Suppose two observations are taken at the same input, their targets are 1 and 3, and the kernel value at this input with itself is 1. Take $\lambda=2$. What prediction does the fitted function make there?

**Solution.** The Gram matrix has all entries equal to one. If $a=\beta_1+\beta_2$, the two equations $a+2\beta_1=1$ and $a+2\beta_2=3$ add to $4a=4$. The prediction is $a=1$. The mean target is 2. The decline toward zero comes from the kernel norm penalty. Directly, the objective at this input is $(1-a)^2+(3-a)^2+2a^2$, which is minimized at the same value.

Prediction at another input $x$ uses $k(x)^\top\beta$ with $`k(x)_i=k(x_i,x)`$. A dense direct solve costs $O(N^3)$ arithmetic and requires $O(N^2)$ memory. With a linear kernel, $K=XX^\top$, so this is ridge regression using an $N\times N$ system. The alternative solve on a feature space of width $d$ uses a $d\times d$ system. With a zero-mean Gaussian process prior of kernel $k$ and independent observation noise of variance $\lambda$, the same expression is the posterior mean.

### Scaling kernels: Nyström and random features

A full kernel matrix stores similarities between every pair of training points. The Nyström method chooses $m$ landmark points with $m\ll N$. Let $K_{Nm}$ store similarities between all $N$ points and the landmarks, and let $K_{mm}$ store similarities among the landmarks. To approximate the similarities involving a point, project its feature vector onto the span of the landmark feature vectors. The projection coefficients for point $x$ solve $K_{mm}c_x=k_m(x)$, where $k_m(x)$ collects its similarities with the landmarks. These are the normal equations for that projection. The inner product of projected features is $k_m(x)^\top K_{mm}^{-1}k_m(z)$, which gives $K_{Nm}K_{mm}^{-1}K_{mN}$ across all training pairs. The inverse in this expression assumes independent landmark features. With redundant landmarks, use the pseudoinverse. Keep the low-rank factorization rather than forming another $N$-by-$`N`$ matrix. Factoring the landmark matrix and multiplying the factors costs on the order of $m^3+Nm^2$ arithmetic operations.

Random Fourier features (Rahimi and Recht, 2007) approximate shift-invariant kernels explicitly. Bochner's theorem represents a continuous shift-invariant PSD kernel as the Fourier transform of a nonnegative measure. That measure has total mass $k(0)$. For the real, symmetric kernels normalized to $k(0)=1$ in this section, the measure is a probability law $p$. The kernel value is then the expectation $`k(x-z)=\mathbb{E}_{\omega\sim p}[\cos(\omega^\top(x-z))]`$. For the RBF kernel, $p$ is Gaussian, $\omega\sim\mathcal{N}(0,2\gamma I)$. Using $`\cos(a-b)=\mathbb{E}_c[2\cos(a+c)\cos(b+c)]`$ with $c$ uniform on $[0,2\pi]$, define

```math
z(x)=\sqrt{\tfrac{2}{D}}\big(\cos(\omega_1^\top x+c_1),\ldots,\cos(\omega_D^\top x+c_D)\big),
```

so that $z(x)^\top z(x')$ is an unbiased Monte Carlo estimate of $k(x,x')$ with error $O(1/\sqrt D)$. A linear model on $z(x)$ approximates the kernel machine at cost $O(ND)$. The same idea of random features connects kernels to wide neural networks: a two-layer network with random, fixed first-layer weights is a random-feature model, and infinitely wide networks trained by gradient descent behave like kernel methods with the neural tangent kernel (Chapter 12).

## Nearest-neighbour methods

### The algorithm and its parameters

$k$-nearest neighbors stores the training observations. For a query, compute its distance to each stored observation and select the $k$ smallest. In classification, predict the label with the most votes among those neighbors. In regression, average their responses. Storing $N$ observations with $d$ features uses $O(Nd)$ space. A direct scan calculates $N$ distances using $O(Nd)$ arithmetic operations. A partial selection suffices if you only need the set of neighbors. Sorting all distances takes an additional $O(N\log N)$ time.

**$k$.** With $k=1$, evaluating on the training examples themselves gives zero training error if the feature vectors are distinct and the distance is zero only for identical inputs. Each point is then its own nearest neighbor. Two identical feature vectors with conflicting labels cannot both be classified correctly by a deterministic predictor. Small neighbor counts can also give boundaries that follow individual noisy observations. Larger $k$ averages over more neighbours, smoothing the boundary and reducing variance at the cost of bias; $k=N$ predicts the majority class everywhere. Choose $k$ by cross-validation. An odd neighbor count prevents a tied unweighted vote with exactly two classes. Distances can still tie at the cutoff.

**Distance.** Euclidean distance is the default; Manhattan ($\ell_1$) is less dominated by single large differences; Minkowski $\ell_p$ interpolates; cosine distance suits text and embeddings, where direction matters more than norm; Mahalanobis distance $\sqrt{(x-z)^\top\Sigma^{-1}(x-z)}$ accounts for correlation and scale, and metric learning learns such a $\Sigma$. Learned embeddings followed by nearest-neighbour search are the backbone of modern retrieval (Chapter 34).

**Scaling.** Distances add contributions of all features, so a feature with a large numeric range dominates. Income in dollars (range $10^5$) swamps age in years (range $10^2$) unless both are standardized. Irrelevant features add noise to every distance, so feature selection matters more for kNN than for methods that learn weights.

**Weighting.** Weighting neighbors by inverse distance gives nearer observations more influence. An exact match has distance zero, so give the zero-distance neighbors all the weight, or choose another explicit convention before using this rule. A kernel can instead supply finite weights. A regression estimate that averages all responses using nonnegative kernel weights and divides by their sum is often called Nadaraya–Watson regression.

### What nearest neighbours can achieve

Cover and Hart (1967) proved that as $N\to\infty$, the error rate of the 1-nearest-neighbour classifier is at most twice the Bayes error rate $R^\ast$ (more precisely at most $R^\ast(2-\frac{K}{K-1}R^\ast)$ for $K$ classes). The intuition: with infinite data the nearest neighbour sits essentially at the query point, so its label is an independent draw from the same conditional distribution; predicting with one random draw errs with probability $\sum_kp_k(1-p_k)$, which is at most $2(1-\max_kp_k)$. If $k\to\infty$ and $k/N\to0$, $k$-NN is universally consistent: its error converges to the Bayes error for any distribution. These are asymptotic statements; the rate at which they are approached degrades badly with dimension.

### The curse of dimensionality

**Neighbourhoods are not local.** For data uniform in the unit cube $[0,1]^d$, a sub-cube containing a fraction $r$ of the data must have side length $r^{1/d}$. To capture 1% of the data, the side is $0.01^{1/d}$: 0.1 in two dimensions, but $0.01^{1/10}\approx0.63$ in ten and $0.01^{1/100}\approx0.955$ in a hundred. A "neighbourhood" holding 1% of the data spans most of the range of every coordinate. Equivalently, holding the neighbourhood size fixed, the number of samples needed to keep it populated grows exponentially in $d$.

**Volume concentrates near the surface.** The fraction of a ball's volume within a thin shell of relative width $\epsilon$ at its surface is $1-(1-\epsilon)^d$, which tends to 1: in 100 dimensions, 99.4% of the volume lies within 5% of the surface. Points sampled uniformly are almost all near the boundary.

**Distances can concentrate.** Suppose two points are independent draws, with identically distributed independent coordinates of variance $\sigma^2>0$ and finite fourth moment. Write $T_j=(x_j-z_j)^2$. Then $\mathbb E T_j=2\sigma^2$. If $v=\mathop{\mathrm{Var}}\nolimits (T_j)$, the sum of the $d$ independent contributions has mean $2d\sigma^2$ and standard deviation $\sqrt{dv}$. The ratio of those two scales is proportional to $1/\sqrt d$. Consequently, for a fixed finite set of independently sampled candidate points, every distance to a random query is near the same scale with high probability as $d$ grows. If the number of candidates also grows, a statement about the smallest and largest distance needs tail assumptions and the growth rate of that candidate count.

Nearest neighbours nevertheless work well on real high-dimensional data when the data lie near a low-dimensional manifold, so the intrinsic dimension, not the ambient one, governs the difficulty, and when the representation makes semantically similar items close, which is what learned embeddings provide.

### Fast search

Brute-force search costs $O(Nd)$ per query. KD-trees partition space with axis-aligned splits and give logarithmic query times in low dimensions, degrading to brute force beyond roughly 20 dimensions; ball trees behave somewhat better. For high-dimensional embeddings, approximate nearest-neighbour methods trade a small loss in recall for orders-of-magnitude speedups: locality-sensitive hashing (random projections whose collision probability increases with similarity), graph-based indices such as HNSW (navigable small-world graphs searched greedily), inverted-file clustering, and product quantization, which compresses vectors into short codes and computes distances by table lookup. Chapter 34 develops these for retrieval.

### Practice choosing neighbors when the cutoff is tied

Suppose four training inputs are $-1,1,1,4$, in that row order, with labels B, A, B and A. For a query at zero, their squared distances are $1,1,1,16$. With two neighbors, three rows compete for two places. Choose smaller row indices when distances tie. The first two neighbors have one vote each, so use the smaller label in sorted order and predict A. This is a separate choice from resolving the distance tie. State both conventions before coding them.

Selection is the same idea as finding the $k$-th smallest element in an unsorted array. Since NumPy indexes from zero, the cutoff sits at position $k-1$, even when $k$ equals the training-set size. Keep every row strictly below the cutoff. Among rows tied at the cutoff, take the earliest ones until there are $k$ rows. A partition's internal order is unspecified, so use the original row indices to resolve ties.

```python
import numpy as np

def knn_classify(X_train, y_train, query, k):
    if not 1 <= k <= len(X_train):
        raise ValueError("k must be between 1 and the number of training rows")
    distances_squared = np.sum((X_train - query) ** 2, axis=1)
    cutoff = np.partition(distances_squared, k - 1)[k - 1]
    nearer = np.flatnonzero(distances_squared < cutoff)
    tied = np.flatnonzero(distances_squared == cutoff)
    picked = np.concatenate((nearer, tied[:k - len(nearer)]))
    labels, votes = np.unique(y_train[picked], return_counts=True)
    return labels[np.argmax(votes)]

knn_x = np.array([[-1.], [1.], [1.], [4.]])
knn_y = np.array(["B", "A", "B", "A"])
knn_query = np.array([0.])
assert knn_classify(knn_x, knn_y, knn_query, 1) == "B"
assert knn_classify(knn_x, knn_y, knn_query, 2) == "A"
assert knn_classify(knn_x, knn_y, knn_query, 4) == "A"

# Compare against a full sort on inputs with repeated integer coordinates.
knn_rng = np.random.default_rng(814)
for _ in range(50):
    points = knn_rng.integers(-2, 3, size=(12, 2))
    labels = knn_rng.integers(0, 3, size=len(points))
    query = knn_rng.integers(-2, 3, size=2)
    d2 = np.sum((points - query) ** 2, axis=1)
    ordered_rows = np.lexsort((np.arange(len(points)), d2))
    for k in range(1, len(points) + 1):
        votes = np.bincount(labels[ordered_rows[:k]], minlength=3)
        assert knn_classify(points, labels, query, k) == votes.argmax()
```

## Naive Bayes

### The model

A generative classifier models $p(y)$ and $p(x\mid y)$ and predicts with Bayes' theorem, $p(y\mid x)\propto p(y)p(x\mid y)$. With $d$ features, modelling $p(x\mid y)$ in full is hopeless: $d$ binary features already have $2^d$ joint configurations per class. Naive Bayes assumes the features are conditionally independent given the class,

```math
p(x\mid y)=\prod_{j=1}^dp(x_j\mid y),
```

reducing the problem to $d$ one-dimensional estimates per class. Prediction, in log space to avoid underflow, is

```math
\hat y=\arg\max_k\Big[\log p(y=k)+\sum_j\log p(x_j\mid y=k)\Big].
```

Training is counting, one pass over the data, $O(Nd)$; prediction is $O(Kd)$.

### Variants

**Gaussian naive Bayes** models each continuous feature as $\mathcal{N}(\mu_{jk},\sigma_{jk}^2)$ within class $k$, fitted by per-class means and variances. It is quadratic discriminant analysis with diagonal covariances. If the variances are shared across classes, the decision boundary is linear.

**Multinomial naive Bayes** models a document as a bag of word counts drawn from a class-specific categorical distribution over the vocabulary: $p(x\mid y=k)\propto\prod_j\theta_{kj}^{x_j}$, with $x_j$ the count of word $j$. The maximum-likelihood estimate of $\theta_{kj}$ is the fraction of all word tokens in class-$`k`$ documents that are word $j$.

**Bernoulli naive Bayes** models presence or absence of each word, so absent words also contribute evidence through $\log(1-\theta_{kj})$. It suits short texts.

### Smoothing

If a word never appears in training documents of class $k$, its maximum-likelihood probability is zero, and one occurrence of that word at test time sets $p(x\mid y=k)=0$, vetoing class $k$ regardless of all other evidence. Additive (Laplace) smoothing adds a pseudo-count $\alpha$ to every count:

```math
\hat\theta_{kj}=\frac{n_{kj}+\alpha}{n_k+\alpha V},
```

where $n_{kj}$ is the count of word $j$ in class $k$, $n_k$ the total count in class $k$, and $V$ the vocabulary size. With $\alpha=1$ this is Laplace's rule. It is the posterior mean under a symmetric Dirichlet prior with parameter $\alpha$ in each entry. With a symmetric Dirichlet prior having parameter $\alpha+1$, the same expression is the posterior mode when $\alpha>0$. The distinction is that the mean uses the posterior parameters directly, while the interior mode subtracts one from each. The same zero-frequency problem, and the same remedy, appear in n-gram language models (Chapter 33).

### Naive Bayes is a linear classifier

A count vector $x$ records how many times each vocabulary word appears. Let $L=\sum_j x_j$ be the document length, $\pi_k$ the prior probability of class $k$, and $\theta_{kj}$ the class's probability for word $j$. Conditional on $L$, the multinomial likelihood is

```math
p(x\mid y=k,L)=\frac{L!}{\prod_j x_j!}\prod_j\theta_{kj}^{x_j}.
```

The factorial term counts the different orders that produce the same count vector. It has the same value for both classes. Bayes' rule gives posterior odds equal to prior odds times a likelihood ratio. The factorial term cancels from that ratio, so taking the logarithm leaves

```math
\log\frac{p(y=1\mid x,L)}{p(y=0\mid x,L)}
=\log\frac{\pi_1}{\pi_0}+\sum_jx_j\log\frac{\theta_{1j}}{\theta_{0j}}.
```

Here $\pi_k$ is taken as the prior at the given length, or as the length-independent prior if the model treats length as given and unrelated to class. If you also model document length as class-dependent, its own log-likelihood ratio must be added. In the fixed-length model, the expression is a linear function of the counts. Its intercept comes from the priors. Each token gives a fixed increase or decrease in the log-odds.

For Bernoulli naive Bayes, let $x_j$ indicate whether word $j$ appears. The word contributes $x_j\log(\theta_{1j}/\theta_{0j})+(1-x_j)\log((1-\theta_{1j})/(1-\theta_{0j}))$. The first term applies when the word is present and the second when it is absent. Collect the terms without $x_j$ into the intercept and the remaining coefficients into a linear function of the indicators. These linear rules can be written in the same form as logistic regression. Naive Bayes estimates the terms from class-conditional statistics. Logistic regression fits the full set of weights jointly to predict labels.

### Why it works despite a false assumption

Words in a document are not conditionally independent given the topic: "San" and "Francisco" co-occur. Correlated features are double-counted, so naive Bayes' posterior probabilities are typically pushed toward 0 and 1 and are poorly calibrated. Classification, however, needs only the correct argmax, which can survive large errors in the probabilities as long as the ranking of classes is preserved (Domingos and Pazzani, 1997). Naive Bayes also has very low variance, because each parameter is estimated from simple counts, so with little data it often beats logistic regression, which needs more data to estimate its jointly fitted weights reliably (Ng and Jordan, 2001). As data grow, logistic regression's lower asymptotic error usually wins. Naive Bayes remains a strong baseline for text classification and spam filtering, and a useful first model whenever data are scarce and features many.

### Generative versus discriminative, summarized

| | Naive Bayes / LDA (generative) | Logistic regression (discriminative) | Linear SVM |
|---|---|---|---|
| Models | $p(x\mid y)p(y)$ | $p(y\mid x)$ | a separating hyperplane |
| Fit by | counting / moment estimates | convex optimization of conditional likelihood | convex optimization of hinge loss |
| Small data | low variance, often better | needs more data | depends on margin |
| Asymptotic error | biased if assumptions fail | lower when the boundary is linear | similar to logistic |
| Probabilities | often poorly calibrated | usually reasonable | none without calibration |
| Missing features | handled by marginalizing | requires imputation | requires imputation |

### Practice with a class whose observed feature does not vary

Gaussian naive Bayes models each feature within each class as a Gaussian, and adds feature log densities because it assumes conditional independence within that class. Suppose the only measured feature is 0 for both examples in class A, and 2 for both examples in class B. The estimated class variances are zero. Substituting these into a Gaussian density would divide by zero. A variance floor is one explicit modeling convention. Use $v=1/4$ for the floor in this example and equal class priors.

For a measurement $x=1.5$, the log score for a class of mean $\mu$ is $\log(1/2)-\frac12\log(2\pi v)-(x-\mu)^2/(2v)$. The log-prior and normalization terms are the same in both classes. The squared distances are $2.25$ and $0.25$. Their difference is 2, so the log odds favor B by $2/(2v)=4$. B's predicted probability is $1/(1+e^{-4})\approx0.982$. A smaller floor would increase confidence even though the data are unchanged. Choose and test the floor on held-out data when the probabilities will be used to make decisions.

## Learning theory of kernels, surrogate losses and local methods

The chapter proves the representer theorem and states Cover and Hart's bound, Bochner's theorem and the curse of dimensionality. An expert follow-up asks what controls how fast a kernel method learns, how many random features are enough, why minimising the hinge loss gives a good classifier but not a probability, why the nearest-neighbour bound holds, and at what rate local methods learn in $d$ dimensions. This section answers each with its assumptions and a laboratory.

### Mercer's theorem, eigenvalue decay and effective dimension

Let $k$ be a continuous positive-semidefinite kernel on a compact set with a probability measure $\rho$ that assigns positive mass to every nonempty open subset. The integral operator $(T_kf)(x)=\int k(x,z)f(z)\thinspace d\rho(z)$ is compact, self-adjoint and positive, so it has eigenvalues $\mu_1\ge\mu_2\ge\cdots\ge0$ and orthonormal eigenfunctions $e_i$ in $L^2(\rho)$. **Mercer's theorem** states that $k(x,z)=\sum_i\mu_ie_i(x)e_i(z)$, with uniform convergence. The feature map is therefore $`\phi(x)=(\sqrt{\mu_i}e_i(x))_i`$, and the RKHS consists of the functions $f=\sum_ia_ie_i$ with $\Vert f\Vert_{\mathcal H}^2=\sum_ia_i^2/\mu_i< \infty$: a function is cheap in RKHS norm when it lives on the leading eigenfunctions. The eigenvalues of the normalised Gram matrix $K/n$ estimate the $\mu_i$.

The decay of $\mu_i$ is the kernel's inductive bias. Smooth kernels such as the Gaussian RBF have eigenvalues that decay faster than any polynomial (exponentially for smooth input densities), so their RKHS contains only very smooth functions. The Laplace kernel $e^{-\gamma|x-z|}$ in one dimension, a Matérn kernel of smoothness $\tfrac12$, has $\mu_i\asymp i^{-2}$, and its RKHS is comparable, on a bounded interval, to a Sobolev space of square-integrable functions with a square-integrable weak first derivative. The quantity that governs learning is the **effective dimension**

```math
d(\lambda)=\sum_i\frac{\mu_i}{\mu_i+\lambda},
```

the trace of the kernel ridge smoother $K(K+n\lambda I)^{-1}$ in population form: eigen-directions with $\mu_i\gg\lambda$ count as one parameter each, those with $\mu_i\ll\lambda$ are suppressed. For kernel ridge regression with noise variance $\sigma^2$, the variance of the estimator is of order $\sigma^2d(\lambda)/n$ and the squared bias is at most $\lambda\Vert f^\ast\Vert_{\mathcal H}^2$. To see how the spectrum controls this quantity, suppose $\mu_i\asymp i^{-b}$ with $b>1$. The last eigenvalues of size comparable to $\lambda$ have indices on the order of $J=\lambda^{-1/b}$. The first $J$ terms each contribute a constant fraction of one. After $J$, each ratio $\mu_i/(\mu_i+\lambda)$ is comparable to $\mu_i/\lambda$. The tail of $\sum_i i^{-b}$ beyond $J$ scales as $J^{1-b}$, so the tail contribution is of order $J^{1-b}/\lambda$, also proportional to $J$. Both contributions give $d(\lambda)\asymp\lambda^{-1/b}$.

Balancing the bias bound of order $\lambda$ against the variance scale $n^{-1}\lambda^{-1/b}$ gives $\lambda\asymp n^{-b/(b+1)}$ and the same order of prediction error under the corresponding design and smoothness assumptions (Caponnetto and De Vito 2007). Approximation bounds for Nyström and random features also depend on how the landmarks and frequencies are sampled. Sampling schemes that concentrate on directions relevant at the chosen $\lambda$ can achieve feature counts tied to $d(\lambda)$ up to logarithmic factors in appropriate settings. Plain uniform sampling has no such blanket guarantee (Rudi, Camoriano and Rosasco 2015; Rudi and Rosasco 2017). For neural networks in the kernel regime (Chapter 12), the NTK's eigenvalue decay plays the same role and explains the spectral bias toward low-frequency functions.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# Kernel spectra: smoothness of the kernel sets eigenvalue decay and the effective dimension.
def kr_spectra(seed=801, n=800):
    g = np.random.default_rng(seed)
    x = np.sort(g.uniform(0, 1, n)); D = np.abs(x[:, None] - x[None, :])
    for name, K in (('RBF (gamma=10)', np.exp(-10 * D**2)), ('Laplace (gamma=10)', np.exp(-10 * D))):
        mu = np.clip(np.linalg.eigvalsh(K / n)[::-1], 0, None)
        dl = {lam: (mu / (mu + lam)).sum() for lam in (1e-2, 1e-3, 1e-4)}
        print(f'{name:18s}: eigenvalues 1,5,20,80: ' + ', '.join(f'{mu[i]:.1e}' for i in (0, 4, 19, 79)) +
              '; effective dimension at lambda=1e-2,1e-3,1e-4: ' + ', '.join(f'{v:.1f}' for v in dl.values()))
with threadpool_limits(4):
    kr_spectra()
```

On 800 uniform points in $[0,1]$, the RBF Gram spectrum with $\gamma=10$ falls from $4.8\times10^{-1}$ (first eigenvalue) to $1.5\times10^{-2}$ (fifth) to rounding level by the twentieth, while the Laplace kernel with the same $\gamma$ still has $5.6\times10^{-3}$ at the twentieth and $3.2\times10^{-4}$ at the eightieth. The effective dimensions at $\lambda=10^{-2}$, $10^{-3}$ and $10^{-4}$ are 4.7, 6.3 and 7.6 for the RBF kernel and 21.8, 67.7 and 193.4 for the Laplace kernel, which grows roughly as $\lambda^{-1/2}$, as $\mu_i\asymp i^{-2}$ predicts.

### How many random features are enough

Random Fourier features estimate $k(x,y)$ by $z(x)^\top z(y)=\frac2D\sum_{j=1}^D\cos(\omega_j^\top x+b_j)\cos(\omega_j^\top y+b_j)$. Each term is $\cos(\omega^\top\Delta)+\cos(\omega^\top(x+y)+2b)$ with $\Delta=x-y$, and the second part has mean zero because $b$ is uniform, so the estimate is unbiased. Its variance per feature is

```math
\mathrm{Var}=\mathbb E\cos^2(\omega^\top\Delta)+\tfrac12-k(\Delta)^2=1+\tfrac12k(2\Delta)-k(\Delta)^2,
```

using $\cos^2a=\tfrac12(1+\cos2a)$, so the estimate's standard deviation is $\sqrt{(1+\frac12k(2\Delta)-k(\Delta)^2)/D}$. Pointwise error therefore falls as $D^{-1/2}$. Rahimi and Recht (2007) prove the uniform version: over a compact set of diameter $R$ in $\mathbb R^d$, $\sup_{x,y}|z(x)^\top z(y)-k(x,y)|\le\epsilon$ with high probability once $D$ is of order $(d/\epsilon^2)\log(\sigma_pR/\epsilon)$, where $\sigma_p^2$ is the second moment of the spectral measure. Uniform kernel accuracy is a demanding target; for learning, what matters is the error of the fitted predictor, and the effective-dimension result above shows that $D$ of order $d(\lambda)\log$ features already give the full-kernel statistical rate. The paired features $(\cos\omega^\top x,\sin\omega^\top x)$ use two scalar coordinates per frequency. Their contribution is exactly $\cos(\omega^\top(x-y))$ by the cosine difference identity. This removes the random-phase term. At the same number of sampled frequencies it reduces variance by $1/(2D)$, where $D$ counts those frequencies. A comparison at fixed feature width also has to account for the two coordinates used by each pair.

```python
# Random Fourier features: unbiased with the predicted variance; error falls as 1/sqrt(D).
def kr_rff(seed=802, d=5, gamma=0.5):
    g = np.random.default_rng(seed)
    x, y = g.standard_normal(d) * 0.6, g.standard_normal(d) * 0.6
    k = lambda v: math.exp(-gamma * v @ v); delta = x - y
    var1 = 1 + 0.5 * k(2 * delta) - k(delta) ** 2               # per-feature variance of 2 cos(w.x+b) cos(w.y+b)
    for D in (10, 100, 1000):
        est = []
        for r in range(4000 if D == 1000 else 20000):
            w = g.normal(0, math.sqrt(2 * gamma), (D, d)); b = g.uniform(0, 2 * math.pi, D)
            est.append(2 / D * np.sum(np.cos(w @ x + b) * np.cos(w @ y + b)))
        est = np.array(est)
        print(f'D={D:4d}: mean {est.mean():.4f} (k={k(delta):.4f}), sd {est.std():.4f}, predicted sd {math.sqrt(var1/D):.4f}')
kr_rff()
```

For a Gaussian kernel value of 0.1302 between two points in five dimensions, the random-feature estimate has mean 0.1292, 0.1311 and 0.1301 at $D=10$, 100 and 1,000, with standard deviations 0.3109, 0.0992 and 0.0320 against the predicted 0.3136, 0.0992 and 0.0314.

### Surrogate losses and classification calibration

Classification minimises the 0–1 risk, which is not convex; SVMs, logistic regression and boosting minimise convex surrogates $\varphi(yf(x))$ of the margin. When does that give a good classifier? Condition on $x$ with $\eta=P(y=1\mid x)$; the conditional surrogate risk of a score $f$ is $\eta\varphi(f)+(1-\eta)\varphi(-f)$. The surrogate is **classification-calibrated** if, for every $\eta\ne\tfrac12$, its minimiser has the sign of $2\eta-1$, with a strict gap to scores of the wrong sign. **Theorem (Bartlett, Jordan and McAuliffe 2006).** A convex $\varphi$ is classification-calibrated if and only if it is differentiable at 0 with $\varphi'(0)<0$. Moreover there is a convex, increasing $\psi$ with $\psi(0)=0$ such that, for every $f$,

```math
\psi\big(R(f)-R^\ast\big)\le R_\varphi(f)-R_\varphi^\ast,
```

so driving the surrogate excess risk to zero drives the classification excess risk to zero. For the hinge loss $\psi(\theta)=|\theta|$, for the exponential loss $\psi(\theta)=1-\sqrt{1-\theta^2}$, and for the logistic loss $\psi$ behaves like $\theta^2/2$ near zero, so a surrogate excess of $\epsilon$ guarantees a classification excess of $O(\epsilon)$ for the hinge but only $O(\sqrt\epsilon)$ for the logistic loss.

The pointwise minimisers explain what the scores mean. For the logistic loss the minimiser is the log-odds $\log(\eta/(1-\eta))$, for the exponential loss half of it, and for the squared hinge $2\eta-1$: these losses are **proper** in the sense of Chapter 11, and the score can be mapped back to a probability. For the hinge loss the minimiser is $\mathrm{sign}(2\eta-1)$, the same score $\pm1$ for $\eta=0.6$ and $\eta=0.99$: the hinge targets the correct class decision at the population optimum and does not identify the class probability from that optimum, which is why SVM scores need Platt scaling or isotonic regression (Chapter 11) and why the SVM is efficient as a classifier (it spends no capacity estimating $\eta$ away from $\tfrac12$). For multiclass problems calibration is subtler: some natural multiclass hinge losses are not calibrated, while the softmax cross-entropy is (Tewari and Bartlett 2007).

```python
# Surrogate losses: the pointwise minimiser of the conditional risk for each loss.
def kr_surrogates():
    from scipy.optimize import minimize_scalar
    losses = {'hinge': lambda m: max(0.0, 1 - m), 'logistic': lambda m: math.log1p(math.exp(-m)),
              'exponential': lambda m: math.exp(-m), 'squared hinge': lambda m: max(0.0, 1 - m) ** 2}
    for eta in (0.6, 0.75, 0.9):
        row = []
        for name, phi in losses.items():
            res = minimize_scalar(lambda f: eta * phi(f) + (1 - eta) * phi(-f), bounds=(-10, 10), method='bounded',
                                  options={'xatol': 1e-10})
            row.append(f'{name} {res.x:+.4f}')
        print(f'eta={eta}: ' + ', '.join(row) + f'; logit {math.log(eta/(1-eta)):+.4f}, half-logit {0.5*math.log(eta/(1-eta)):+.4f}, 2eta-1 {2*eta-1:+.4f}')
kr_surrogates()
```

Numerically minimising the conditional risk confirms the minimisers: at $\eta=0.6$, 0.75 and 0.9 the hinge loss gives $+1$ each time, the logistic loss gives $+0.4055$, $+1.0986$ and $+2.1972$ (the log-odds), the exponential loss half of those values, and the squared hinge $2\eta-1$ ($+0.2$, $+0.5$, $+0.8$).

### Why nearest neighbours work, and how fast

**Cover–Hart, binary case, with proof.** Let $\eta(x)$ be continuous and the feature distribution have compact support. Fix a query $x$ in the support. Every ball of radius $\epsilon>0$ around it has some probability mass $p_\epsilon>0$. The chance all $n$ training inputs miss that ball is $(1-p_\epsilon)^n$. These probabilities are summable in $n$, so almost surely the nearest training input is eventually inside the ball. Applying this to a countable sequence of radii tending to zero gives convergence of the neighbor's location. Conditional on the query and the training locations, their labels are independent, with probabilities $\eta(x)$ and $\eta(x_{(1)})$ of label one. Continuity of $\eta$ makes these probabilities agree in the limit. The 1-NN classifier errs when they differ, which happens with probability $2\eta(x)(1-\eta(x))$, so the asymptotic risk is $R_{1\mathrm{NN}}=\mathbb E[2\eta(1-\eta)]$. Write $r(x)=\min(\eta(x),1-\eta(x))$, the conditional Bayes risk, so $R^\ast=\mathbb Er$ and $2\eta(1-\eta)=2r(1-r)$. Then

```math
R_{1\mathrm{NN}}=2\thinspace\mathbb E[r(1-r)]=2\big(R^\ast-\mathbb Er^2\big)\le2\big(R^\ast-(R^\ast)^2\big)=2R^\ast(1-R^\ast),
```

using Jensen's inequality $\mathbb Er^2\ge(\mathbb Er)^2$. $\square$ The bound is tight when $r$ is constant, and it shows both the strength and the limit of 1-NN: it is never worse than twice the Bayes risk, but it is not consistent, because a single neighbour's label is noisy. **Stone's theorem** (1977) repairs that: $k$-NN with $k\to\infty$ and $k/n\to0$ is universally consistent, its risk converging to $R^\ast$ for distributions on finite-dimensional Euclidean space with a suitable tie rule, without requiring continuity of $\eta$.

Consistency says nothing about speed. Here is the scaling in a regular setting. Suppose the input density is bounded away from zero locally, the query is in the interior of a $d$-dimensional region, and a ball of radius $r$ around it contains a probability mass proportional to $r^d$. Such a ball holds about $nr^d$ observations, so the radius needed to include $k$ of them scales as $(k/n)^{1/d}$. If the regression function is Lipschitz, meaning its value changes by at most a constant times the distance, the bias from averaging within that ball is at most a constant times its radius. Its squared bias is then of order at most $(k/n)^{2/d}$. Given the selected inputs, averaging $k$ independent response errors of common variance $\sigma^2$ contributes variance $\sigma^2/k$. Balancing the scales means $k^{2/d}n^{-2/d}\asymp k^{-1}$, or $k\asymp n^{2/(d+2)}$. Substitution gives error of order $n^{-2/(d+2)}$, the classical minimax scale for Lipschitz regression under regular design and noise conditions (Stone 1982; Györfi et al. 2002). The exponent is the curse of dimensionality in its quantitative form: to halve the error in $d=1$ takes about 2.8 times more data, in $d=8$ about 32 times, in $d=100$ about $2^{51}$ times. Methods escape it only by assuming more: smoothness of higher order (kernel methods with rates $n^{-b/(b+1)}$ set by the spectrum), low intrinsic dimension (where $d$ in the exponent is the manifold dimension, which is why nearest neighbours on learned embeddings work), or structure such as additivity or sparsity.

```python
# 1-NN error against the Cover-Hart limit, and kNN regression rates in 1 and 8 dimensions.
from scipy.spatial import cKDTree
def kr_knn(seed=803):
    g = np.random.default_rng(seed)
    eta = lambda x: 0.5 + 0.4 * np.sin(3 * x[:, 0])             # P(y=1|x) on [0,1]^2
    Xt = g.uniform(0, 1, (200000, 2)); et = eta(Xt)
    bayes = np.mean(np.minimum(et, 1 - et)); limit = np.mean(2 * et * (1 - et))
    for n in (100, 1000, 10000, 100000):
        X = g.uniform(0, 1, (n, 2)); y = g.uniform(size=n) < eta(X)
        yt = g.uniform(size=len(Xt)) < et
        _, idx = cKDTree(X).query(Xt[:50000])
        print(f'1-NN, n={n:6d}: error {np.mean(y[idx] != yt[:50000]):.4f}; '
              f'limit E[2 eta(1-eta)] {limit:.4f}; Bayes {bayes:.4f}; Cover-Hart bound 2R*(1-R*) {2*bayes*(1-bayes):.4f}')
    for d in (1, 8):
        f = lambda x: np.sin(2 * x.sum(1) / math.sqrt(d))
        errs = []
        for n in (1000, 8000, 64000):
            X = g.uniform(0, 1, (n, d)); y = f(X) + 0.3 * g.standard_normal(n)
            Q = g.uniform(0, 1, (4000, d)); k = max(1, int(round(n ** (2 / (d + 2)))))
            _, idx = cKDTree(X).query(Q, k=k)
            pred = y[idx].mean(1) if k > 1 else y[idx]
            errs.append(np.mean((pred - f(Q)) ** 2))
        slope = math.log(errs[2] / errs[0]) / math.log(64)
        print(f'kNN regression, d={d}: MSE at n=1000,8000,64000: ' + ', '.join(f'{e:.5f}' for e in errs) +
              f'; fitted exponent {slope:.3f} (theory -2/(d+2) = {-2/(d+2):.3f})')
kr_knn()
```

With $\eta(x)=0.5+0.4\sin(3x_1)$ on $[0,1]^2$, the Bayes risk is 0.2348, the asymptotic 1-NN risk $\mathbb E[2\eta(1-\eta)]$ is 0.3326, and the Cover–Hart bound is 0.3593. The measured 1-NN error is 0.3108 at $n=100$ and 0.3341, 0.3374 and 0.3330 at $n=10^3$, $10^4$ and $10^5$: it converges to $\mathbb E[2\eta(1-\eta)]$, not to the Bayes risk. For $k$-NN regression with $k=n^{2/(d+2)}$, the mean squared error falls from 0.00141 to 0.00005 between $n=1000$ and 64,000 in one dimension (fitted exponent $-0.791$) but only from 0.04700 to 0.01505 in eight dimensions (exponent $-0.274$); both are a little steeper than the worst-case exponents $-0.667$ and $-0.200$, because this target is smoother than merely Lipschitz.

**Exercise 8.T1.** Two kernels give the same training error; one has effective dimension 15 at the chosen $\lambda$ and the other 400, with $n=2000$. Which do you expect to generalise better, and what assumption does that rely on? **Solution.** The variance term $\sigma^2d(\lambda)/n$ is about 27 times smaller for the first, so it should generalise better if both fit the target comparably, that is, if the target has a small RKHS norm for the first kernel. If the target is rough relative to the smoother kernel, its bias term dominates and the comparison can reverse.

**Exercise 8.T2.** A team trains an SVM and reports "probabilities" by passing the decision values through a sigmoid with slope 1. What is wrong, and what is the fix? **Solution.** The hinge loss's conditional minimiser is $\mathrm{sign}(2\eta-1)$, so the decision value is not an estimate of the log-odds and the slope-1 sigmoid has no justification. Fit a calibration map on held-out data (Platt scaling fits slope and intercept by logistic regression on the scores; isotonic regression fits a monotone map), or train with a proper loss such as the logistic loss.

**Exercise 8.T3.** With a million training points, does 1-NN reach the Bayes error? **Solution.** No. Its limit is $\mathbb E[2\eta(1-\eta)]$, which equals the Bayes risk only when $\eta\in\lbrace0,\tfrac12,1\rbrace$ everywhere. Growing $k$ with $n$ ($k\to\infty$, $k/n\to0$) is needed for consistency, and the rate at which the error approaches $R^\ast$ depends on dimension and smoothness.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

# Linear SVM by stochastic subgradient descent on the hinge loss (Pegasos).
N = 400
X = np.vstack([rng.normal([2, 2], 1.0, (N // 2, 2)), rng.normal([-2, -2], 1.0, (N // 2, 2))])
y = np.r_[np.ones(N // 2), -np.ones(N // 2)]
Xb = np.column_stack([X, np.ones(N)])          # bias as a feature (penalized here, for brevity)
lam, w = 0.01, np.zeros(3)
for t in range(1, 20001):
    i = rng.integers(N); eta = 1 / (lam * t)
    margin = y[i] * (w @ Xb[i])
    w = (1 - eta * lam) * w + (eta * y[i] * Xb[i] if margin < 1 else 0)
print("train accuracy:", (np.sign(Xb @ w) == y).mean(), " margin width 2/||w||:", 2 / np.linalg.norm(w[:2]))

# Kernel ridge regression with an RBF kernel, and its random-Fourier-feature approximation.
def rbf(A, B, gamma):
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * d2)
Xr = rng.uniform(-3, 3, (300, 1)); yr = np.sin(2 * Xr[:, 0]) + 0.1 * rng.standard_normal(300)
Xt = np.linspace(-3, 3, 200)[:, None]
gamma, lam = 2.0, 1e-2
beta = np.linalg.solve(rbf(Xr, Xr, gamma) + lam * np.eye(300), yr)
pred_exact = rbf(Xt, Xr, gamma) @ beta
D = 2000
W = rng.normal(0, np.sqrt(2 * gamma), (1, D)); c = rng.uniform(0, 2 * np.pi, D)
Z = lambda A: np.sqrt(2 / D) * np.cos(A @ W + c)
Zr = Z(Xr)
wf = np.linalg.solve(Zr.T @ Zr + lam * np.eye(D), Zr.T @ yr)
pred_rff = Z(Xt) @ wf
print("max |exact - RFF| =", np.abs(pred_exact - pred_rff).max(),
      " kernel approx error =", np.abs(Zr[:5] @ Zr[:5].T - rbf(Xr[:5], Xr[:5], gamma)).max())

# Distance concentration: relative spread of distances shrinks like 1/sqrt(d).
for d in [2, 10, 100, 1000]:
    P = rng.random((500, d)); q = rng.random(d)
    dist = np.linalg.norm(P - q, axis=1)
    print(d, round(dist.std() / dist.mean(), 4), round(dist.max() / dist.min(), 3))

# Multinomial naive Bayes with Laplace smoothing on toy count data.
V = 6
docs = np.array([[3, 0, 1, 0, 0, 0], [2, 1, 0, 0, 0, 0], [0, 0, 0, 2, 3, 1], [0, 1, 0, 3, 1, 2]])
labels = np.array([0, 0, 1, 1]); alpha = 1.0
log_prior = np.log(np.bincount(labels) / len(labels))
counts = np.array([docs[labels == k].sum(0) for k in range(2)])
log_theta = np.log((counts + alpha) / (counts.sum(1, keepdims=True) + alpha * V))
test = np.array([1, 0, 0, 0, 0, 1])           # contains word 5, never seen in class 0
scores = log_prior + test @ log_theta.T
print("class scores:", scores, "-> predicted", scores.argmax())
```

## Check the classifier's intercept and Gaussian scores

For a linear SVM with mean hinge loss, write $m_i=y_i(x_i^\top w+b)$ for the signed margin. If $m_i<1$, the hinge term $1-m_i$ contributes $-y_ix_i$ to the derivative with respect to the weight vector and $-y_i$ to the derivative with respect to the intercept. If $m_i>1$, both contributions vanish. At $m_i=1$ the implementation below chooses zero, one valid subgradient. The slope penalty $\lambda\Vert w\Vert^2/2$ adds $\lambda w$ to the slope gradient. It adds nothing to the intercept gradient.

For two training pairs $(x,y)=(0,-1)$ and $(2,1)$, start at $w=b=0$. Both margins are zero, so the slope derivative is $(0-2)/2=-1$ and the intercept derivative is $(1-1)/2=0$. One step of size 0.1 gives $w=0.1$ and leaves $b=0$. With more steps an unpenalized intercept can move the separating line away from the origin. This fixture uses the mean loss so duplicating the full batch leaves its updates unchanged.

```python
import numpy as np

def train_linear_hinge(X, y, penalty, step_size, steps):
    weight = np.zeros(X.shape[1])
    bias = 0.0
    for _ in range(steps):
        active = y * (X @ weight + bias) < 1
        score_gradient = -y * active / len(y)
        weight -= step_size * (X.T @ score_gradient + penalty * weight)
        bias -= step_size * score_gradient.sum()
    return weight, bias

hinge_x = np.array([[0.0], [2.0]])
hinge_y = np.array([-1.0, 1.0])
weight_h, bias_h = train_linear_hinge(hinge_x, hinge_y, 0.1, 0.1, 1)
assert np.allclose(weight_h, [0.1]) and bias_h == 0
weight_h, bias_h = train_linear_hinge(hinge_x, hinge_y, 0.1, 0.1, 500)
assert np.array_equal(np.sign(hinge_x @ weight_h + bias_h), hinge_y)
```

For Gaussian naive Bayes, the fit stores a mean and variance for each feature within each class. To score new rows, it adds the log prior to the sum of the feature log densities. In the example below, class A has three rows at zero, and class B has one row at two. With the same variance floor in both classes, an observation at the midpoint has the same density in each. The estimated prior of A is three times as large, so A wins. A fit with equal priors would tie at that point. This is a useful diagnostic because it isolates the effect of priors from that of the data likelihood.

```python
def gaussian_naive_bayes_fit(X, y, floor):
    if floor <= 0:
        raise ValueError("the variance floor must be positive")
    classes, counts = np.unique(y, return_counts=True)
    by_class = [X[y == label] for label in classes]
    means = np.array([group.mean(axis=0) for group in by_class])
    variances = np.maximum(np.array([group.var(axis=0) for group in by_class]), floor)
    return classes, np.log(counts / len(y)), means, variances

def gaussian_naive_bayes_scores(X, fitted):
    _, log_prior, means, variances = fitted
    square_error = (X[:, None, :] - means[None, :, :]) ** 2
    terms = np.log(2 * np.pi * variances) + square_error / variances
    return log_prior - 0.5 * terms.sum(axis=-1)

nb_x = np.array([[0.0], [0.0], [0.0], [2.0]])
nb_y = np.array(["A", "A", "A", "B"])
nb_fit = gaussian_naive_bayes_fit(nb_x, nb_y, 0.25)
nb_scores = gaussian_naive_bayes_scores(np.array([[1.0], [2.0]]), nb_fit)
assert np.isclose(nb_scores[0, 0] - nb_scores[0, 1], np.log(3))
assert nb_fit[0][nb_scores.argmax(axis=1)].tolist() == ["A", "B"]
```

## Interview questions with model answers

**"Derive the SVM dual and explain support vectors."** Form the Lagrangian with $\alpha_i\ge0$, set derivatives in $w$ and $b$ to zero to get $w=\sum_i\alpha_iy_ix_i$ and $\sum_i\alpha_iy_i=0$, substitute, and obtain a quadratic program in $\alpha$ involving only inner products. Complementary slackness forces $\alpha_i=0$ for points beyond the margin, so the solution depends only on the support vectors on or inside it.

**"What does $C$ do?"** It weighs margin violations against margin width. Large $C$ fits the training data tightly with a narrow margin (high variance); small $C$ allows violations for a wider margin (more bias). In the hinge-loss form it is an inverse regularization strength.

**"What is the kernel trick, and what makes a function a valid kernel?"** Algorithms that use data only through inner products can replace them with $k(x,z)=\langle\phi(x),\phi(z)\rangle$, working implicitly in a possibly infinite-dimensional feature space. A function is a valid kernel exactly when all its Gram matrices are symmetric PSD.

**"How does $\gamma$ affect an RBF SVM?"** It is an inverse squared length scale. Large $\gamma$ makes each point's influence very local, producing complex boundaries that overfit; small $\gamma$ makes the model nearly linear and underfit.

**"Why does kNN struggle in high dimensions?"** Neighbourhoods containing a fixed fraction of the data span most of each coordinate's range, and pairwise distances concentrate around their mean, so nearest neighbours are barely nearer than random points. It works when data have low intrinsic dimension or when a learned representation makes distances meaningful.

**"Naive Bayes assumes independence, which is false. Why does it work?"** Classification needs only the correct ranking of class scores, which often survives miscalibrated probabilities; its parameter estimates have low variance, so it excels with little data. Its probabilities are overconfident because correlated evidence is double-counted.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Kernel and SVM questions appear in research-scientist mathematics rounds (reported, for example, in candidate accounts of DeepMind interviews), while nearest neighbours and naive Bayes are standard breadth checks.

**Q1 (math). "Write the soft-margin SVM as a loss plus regularizer, and say what the margin is."** The primal problem $\min_{w,b,\xi}\tfrac12\Vert w\Vert^2+C\sum_i\xi_i$ subject to $y_i(w^\top x_i+b)\ge1-\xi_i$, $\xi_i\ge0$ has, at the optimum, $\xi_i=\max(0,1-y_if(x_i))$. Substituting gives the unconstrained form $\min_{w,b}\sum_i\max(0,1-y_if(x_i))+\tfrac{1}{2C}\Vert w\Vert^2$: hinge loss plus an $\ell_2$ penalty. The geometric margin, the distance from the decision boundary to the hyperplanes $f(x)=\pm1$, is $1/\Vert w\Vert$, so the width between them is $2/\Vert w\Vert$, and minimizing $\Vert w\Vert$ maximizes it. Compared with logistic regression, whose loss $\log(1+e^{-yf})$ is never exactly zero, the hinge loss is zero for points beyond the margin, which is what makes the dual solution sparse: only points on or inside the margin become support vectors. Logistic regression gives calibrated-looking probabilities; the SVM score needs Platt scaling (Q10) to be read as one.

**Q2 (math). "Is the product of two kernels a kernel? Is $\tanh(a\thinspace x^\top y+c)$?"** A function is a valid (positive-semidefinite) kernel when every Gram matrix it produces is positive semidefinite. Sums of kernels are kernels, since sums of PSD matrices are PSD. For products, the Gram matrix is the elementwise (Hadamard) product of two PSD matrices, which is PSD by the Schur product theorem: writing $K_1=\sum_iu_iu_i^\top$ and $K_2=\sum_jv_jv_j^\top$, $K_1\odot K_2=\sum_{i,j}(u_i\odot v_j)(u_i\odot v_j)^\top$. Equivalently, the feature map of the product is the tensor product of the feature maps. Hence polynomials of kernels with non-negative coefficients, and $\exp(k)$, are kernels, which is one way to prove that the RBF kernel is valid. The sigmoid kernel $\tanh(a\thinspace x^\top y+c)$, despite being offered by SVM libraries, is not PSD for all parameter values; for example with $c<0$ its diagonal entries $\tanh(a\Vert x\Vert^2+c)$ are negative for small $\Vert x\Vert$, which is impossible for a PSD matrix. Interviewers like this question because "it is in scikit-learn" is not a proof.

**Q3 (math). "What is the feature space of the RBF kernel?"** In one dimension, $e^{-\gamma(x-y)^2}=e^{-\gamma x^2}e^{-\gamma y^2}e^{2\gamma xy}$, and expanding the last factor, $e^{2\gamma xy}=\sum_{k\ge0}(2\gamma)^kx^ky^k/k!$. So $k(x,y)=\langle\phi(x),\phi(y)\rangle$ with the infinite-dimensional feature map $\phi_k(x)=e^{-\gamma x^2}\sqrt{(2\gamma)^k/k!}\thinspace x^k$, $k=0,1,2,\dots$: a weighted polynomial basis of every degree. The kernel trick lets one fit models in this space without computing the features. The RBF kernel is universal: on a compact domain its feature space can approximate any continuous function. Its bandwidth $\gamma$ controls smoothness: large $\gamma$ makes the Gram matrix close to the identity (every point similar only to itself, overfitting), and small $\gamma$ makes it close to a matrix of ones (underfitting, and ill-conditioning, Chapter 1, Q11).

**Q4 (math). "State the representer theorem and explain why it matters."** For any loss $\ell$ and regularized problem $\min_{f\in\mathcal{H}}\sum_i\ell(y_i,f(x_i))+\lambda\Vert f\Vert_{\mathcal{H}}^2$ over a reproducing-kernel Hilbert space, a minimizer exists of the form $f(x)=\sum_{i=1}^n\alpha_ik(x_i,x)$. The proof decomposes any $f$ into its projection onto the span of $\lbrace k(x_i,\cdot)\rbrace$ plus an orthogonal part; by the reproducing property $f(x_i)=\langle f,k(x_i,\cdot)\rangle$, the orthogonal part does not change any $f(x_i)$, so it does not affect the loss, while it increases the norm. So it must be zero. The consequence is that an optimization over an infinite-dimensional function space becomes one over $n$ coefficients: kernel ridge regression gives $\alpha=(K+\lambda I)^{-1}y$, and the SVM dual is a quadratic program in $\alpha$. The cost is that prediction requires all training points with nonzero $\alpha_i$, and training scales as $O(n^3)$ time and $O(n^2)$ memory, which is the reason for the approximations in Q5.

**Q5 (depth). "Kernel methods are $O(n^3)$. How do you scale them to millions of points?"** Two families of approximations exist. Random Fourier features use Bochner's theorem: a shift-invariant kernel is the Fourier transform of a non-negative measure, so for the RBF kernel $e^{-\Vert x-y\Vert^2/(2\ell^2)}$, sampling $\omega\sim\mathcal{N}(0,\ell^{-2}I)$ and $b\sim\mathrm{Uniform}[0,2\pi]$ gives $\mathbb{E}[2\cos(\omega^\top x+b)\cos(\omega^\top y+b)]=k(x,y)$. With $D$ features $z(x)=\sqrt{2/D}\thinspace\cos(\Omega x+b)$, a linear model on $z$ approximates the kernel model at cost $O(nD^2)$, with approximation error decreasing like $1/\sqrt D$. The Nyström method instead picks $m$ landmark points and approximates $K\approx K_{nm}K_{mm}^{-1}K_{mn}$, which adapts to the data distribution and is usually more accurate for the same rank. Other answers are inducing-point methods for Gaussian processes (Chapter 55) and exact iterative solvers (conjugate gradients with GPU matrix–vector products), which avoid forming the factorization.

**Q6 (math). "What is the asymptotic error of the 1-nearest-neighbour classifier?"** Cover and Hart showed that as $n\to\infty$, the 1-NN error $R_1$ satisfies $R^\ast\le R_1\le R^\ast(2-\tfrac{K}{K-1}R^\ast)\le2R^\ast$, where $R^\ast$ is the Bayes error and $K$ the number of classes. The intuition for two classes: the nearest neighbour of $x$ converges to $x$ itself, so its label is an independent draw from the same conditional distribution $\eta(x)$; the classifier errs when the two draws differ, which has probability $2\eta(1-\eta)$, while the Bayes error at $x$ is $\min(\eta,1-\eta)$, and $2\eta(1-\eta)\le2\min(\eta,1-\eta)$. With $k\to\infty$ neighbours and $k/n\to0$, $k$-NN is consistent, approaching $R^\ast$. The guarantee is asymptotic: the sample size needed grows exponentially with the intrinsic dimension of the data (Q7), which is why nearest-neighbour methods are applied to learned embeddings rather than raw features.

**Q7 (depth). "Explain the curse of dimensionality with two numbers."** First, volume concentrates near the boundary: the fraction of a unit ball in $d$ dimensions within distance $0.01$ of its surface is $1-0.99^d$, which is $`10\%`$ for $d=10$ and $`99.3\%`$ for $d=500$. Second, distances concentrate: for points drawn uniformly in a cube, the ratio between the largest and smallest distance from a query to the data approaches one as $d$ grows, because the squared distance is a sum of $d$ independent terms whose relative spread shrinks like $1/\sqrt d$. With 1,000 random points, this ratio is about 50 in two dimensions and about 1.1 in a thousand (laboratory values), so "nearest" carries little information. Neighbourhood methods therefore need either data that lie near a low-dimensional manifold, which is often true for real data, or a learned representation in which distances are meaningful. The same concentration makes cosine similarities of random embeddings cluster near zero (Chapter 1, Q7).

**Q8 (math). "Show that multinomial naive Bayes is a linear classifier."** With word counts $x_w$ and class-conditional word probabilities $\theta_{cw}$, naive Bayes computes $\log p(c\mid x)=\log\pi_c+\sum_wx_w\log\theta_{cw}+\text{const}$. The class score is linear in the counts with weights $\log\theta_{cw}$, so the decision boundary between two classes, $\log(\pi_1/\pi_0)+\sum_wx_w\log(\theta_{1w}/\theta_{0w})=0$, is a hyperplane. It is the same family as logistic regression, but the weights are estimated generatively by counting instead of discriminatively by maximizing the conditional likelihood. A word never seen in class $c$ gets $\theta_{cw}=0$ and a weight of $-\infty$, so a single occurrence vetoes the class; Laplace (add-one) smoothing, $\theta_{cw}=(n_{cw}+1)/(n_c+V)$, prevents this and corresponds to a Dirichlet prior.

**Q9 (stats). "Naive Bayes or logistic regression: which wins with little data, and which with a lot?"** Ng and Jordan (2002) compared the generative-discriminative pair and found that naive Bayes approaches its (higher) asymptotic error with $O(\log d)$ examples, while logistic regression needs $O(d)$ examples to approach its (lower) asymptotic error. So naive Bayes often wins with few examples and logistic regression with many, with a crossover that depends on how badly the independence assumption is violated. The explanation is that naive Bayes estimates each parameter from simple counts with low variance, and its bias comes from the independence assumption; logistic regression has no such bias but higher variance. Correlated features, such as repeated words or bigrams that duplicate unigrams, make naive Bayes double-count evidence, so its probabilities are overconfident even when its ranking is fine. This is a good example of a general rule: a model with the wrong assumptions can still win at small sample sizes.

**Q10 (breadth). "How do you get probabilities from an SVM?"** The SVM score $f(x)$ is a signed decision score. For a linear SVM with nonzero weight $w$, divide $f(x)$ by $\Vert w\Vert$ to obtain distance with sign. A calibrated probability needs a further mapping. Platt scaling fits a one-dimensional logistic regression $p(y=1\mid f)=\sigma(af+b)$ on held-out scores, either a validation split or cross-validated predictions, because scores on the training data are biased (the training points are pushed beyond the margin). Isotonic regression is a non-parametric alternative that needs more data. The same procedures calibrate any classifier (Chapter 11). For multiclass SVMs, one-versus-rest or one-versus-one scores are calibrated per pair and combined by pairwise coupling. The interview point is that the SVM optimizes a margin-based surrogate whose minimizer is the sign of $\eta(x)-1/2$, not $\eta(x)$ itself, so probabilities must be learned separately, while logistic loss is a proper scoring rule whose minimizer is $\eta(x)$.

**Q11 (stats). "Can the number of support vectors tell you something about generalization?"** Yes. If a point is not a support vector, removing it from the training set does not change the solution, so it is classified correctly by the leave-one-out model trained without it, and the leave-one-out error is at most the fraction of support vectors, $`\#\mathrm{SV}/n`$. Taking expectations gives Vapnik's bound: the expected test error of an SVM trained on $n-1$ points is at most the expected fraction of support vectors in a sample of $n$. A model in which most points are support vectors is therefore suspect: either $C$ is small and the margin wide with many violations, or the kernel is poorly matched (for instance, $\gamma$ too large, so every point is its own support vector). In practice the bound is loose, but the fraction of support vectors is a cheap diagnostic, and it also sets the prediction cost.

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import LeaveOneOut, cross_val_score
rng = np.random.default_rng(0)

# Q2: Hadamard product of PSD Gram matrices is PSD; tanh kernel can have negative diagonal.
X = rng.standard_normal((30, 3)); K1 = X @ X.T; K2 = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1))
print("Q2 min eigenvalue of K1*K2:", np.linalg.eigvalsh(K1 * K2).min())
Kt = np.tanh(1.0 * X @ X.T - 1.0)
print("Q2 tanh kernel: min diagonal", Kt.diagonal().min().round(3), " min eigenvalue", np.linalg.eigvalsh(Kt).min().round(3))

# Q3: truncated feature map of the 1-D RBF kernel.
g = 0.5; x, y = 0.7, -0.4; k = np.arange(30)
from math import factorial
phi = lambda t: np.exp(-g * t ** 2) * np.sqrt((2 * g) ** k / np.array([factorial(int(i)) for i in k], float)) * t ** k
print("Q3 feature-map inner product vs kernel:", phi(x) @ phi(y), np.exp(-g * (x - y) ** 2))

# Q5: random Fourier features approximate the RBF kernel; error ~ 1/sqrt(D).
Xs = rng.standard_normal((200, 5)); ell = 1.5
Kexact = np.exp(-((Xs[:, None] - Xs[None]) ** 2).sum(-1) / (2 * ell ** 2))
for D in (100, 1000, 10000):
    Om = rng.standard_normal((D, 5)) / ell; b = rng.uniform(0, 2 * np.pi, D); Z = np.sqrt(2 / D) * np.cos(Xs @ Om.T + b)
    print(f"Q5 D={D:>5}: max |K - ZZ^T| = {np.abs(Kexact - Z @ Z.T).max():.3f}")

# Q6: 1-NN error approaches 2 eta (1 - eta) for a constant eta.
eta = 0.2; n = 20000; Xn = rng.random((n, 1)); yn = rng.random(n) < eta; Xq = rng.random((5000, 1)); yq = rng.random(5000) < eta
order = np.argsort(Xn[:, 0]); pos = np.clip(np.searchsorted(Xn[order, 0], Xq[:, 0]), 1, n - 1)
left, right = order[pos - 1], order[pos]; nn = np.where(np.abs(Xn[left, 0] - Xq[:, 0]) < np.abs(Xn[right, 0] - Xq[:, 0]), left, right)
print("Q6 1-NN error:", np.mean(yn[nn] != yq), " 2 eta (1-eta) =", 2 * eta * (1 - eta), " Bayes error:", eta)

# Q7: shell volume fraction and distance concentration.
print("Q7 1 - 0.99^d for d = 10, 500:", round(1 - 0.99 ** 10, 3), round(1 - 0.99 ** 500, 4))
for d in (2, 1000):
    P = rng.random((1000, d)); q = rng.random(d); dist = np.linalg.norm(P - q, axis=1)
    print(f"Q7 d={d}: max/min distance ratio = {dist.max() / dist.min():.2f}")

# Q8: multinomial NB decision function is linear in the counts.
from sklearn.naive_bayes import MultinomialNB
Xc = rng.poisson(1.0, (300, 20)); yc = (Xc[:, :5].sum(1) > Xc[:, 5:10].sum(1)).astype(int)
nb = MultinomialNB(alpha=1.0).fit(Xc, yc); w = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]; b0 = nb.class_log_prior_[1] - nb.class_log_prior_[0]
lp = nb.predict_joint_log_proba(Xc) if hasattr(nb, "predict_joint_log_proba") else nb._joint_log_likelihood(Xc)
print("Q8 NB log-odds equals linear function:", np.abs((lp[:, 1] - lp[:, 0]) - (Xc @ w + b0)).max())

# Q11: leave-one-out error <= fraction of support vectors.
Xb, yb = make_classification(n_samples=120, n_features=5, random_state=1)
svm = SVC(C=1.0, kernel='rbf', gamma='scale').fit(Xb, yb)
loo = 1 - cross_val_score(SVC(C=1.0, kernel='rbf', gamma='scale'), Xb, yb, cv=LeaveOneOut()).mean()
print("Q11 LOO error:", round(loo, 3), " fraction of SVs:", round(len(svm.support_) / len(yb), 3))
```

## Exercises

**Exercise 8.1.** Show that the hard-margin SVM solution is unchanged if a training point that is not a support vector is removed.

*Solution.* Removing a point with $\alpha_i=0$ leaves the remaining multipliers optimal for the reduced dual (the objective and constraints restricted to the other points are unchanged, and the old optimum remains feasible and satisfies the KKT conditions). Equivalently, the primal constraint of that point was inactive.

**Exercise 8.2.** Prove that $k(x,z)=(x^\top z+1)^2$ is a valid kernel and give an explicit feature map for $x\in\mathbb{R}^2$.

*Solution.* $(x^\top z+1)^2=(x^\top z)^2+2x^\top z+1$, a sum of valid kernels. Explicitly, $\phi(x)=(x_1^2,x_2^2,\sqrt2x_1x_2,\sqrt2x_1,\sqrt2x_2,1)$.

**Exercise 8.3.** For uniform data in $[0,1]^d$ with $N=10^6$ points, what side length must a sub-cube have to contain 10 points on average when $d=20$?

*Solution.* The fraction needed is $10^{-5}$, so the side is $(10^{-5})^{1/20}=10^{-0.25}\approx0.56$, more than half the range of every coordinate.

**Exercise 8.4.** In multinomial naive Bayes with vocabulary size 50,000, class $k$ contains 10,000 word tokens and word $j$ never appears in it. What probability does Laplace smoothing ($\alpha=1$) assign, and how does it compare with a word that appeared 10 times?

*Solution.* $1/(10{,}000+50{,}000)\approx1.7\times10^{-5}$ versus $11/60{,}000\approx1.8\times10^{-4}$. With a vocabulary much larger than the class's token count, Laplace smoothing moves a lot of mass to unseen words; smaller $\alpha$ is often better for text.

**Exercise 8.5.** Show that the soft-margin dual has the box constraint $0\le\alpha_i\le C$.

*Solution.* The Lagrangian gains $C\sum_i\xi_i-\sum_i\alpha_i\xi_i-\sum_i\mu_i\xi_i$. Setting $\partial/\partial\xi_i=C-\alpha_i-\mu_i=0$ with $\mu_i\ge0$ gives $\alpha_i\le C$, and the $\xi_i$ terms then vanish from the dual objective, which is otherwise unchanged.

**Exercise 8.6.** How does rescaling one input feature affect an RBF SVM, nearest neighbors, and a threshold decision tree?

*Solution.* Rescaling one feature multiplies its squared-distance contribution by the square of the scale factor. It can therefore change which neighbor is closest or how much the RBF kernel changes. Standardize when equalized feature scales suit the task, or deliberately weight features to reflect the desired distance. A strictly increasing transformation preserves a feature's order, so an exact threshold tree can still obtain the same training partitions with transformed thresholds. Approximations that use fixed bins or numerical cutoffs can behave differently.

## Fundamentals and follow-up

### Kernels and similarity

**Fundamentals.** A linear kernel is the dot product $k(x,z)=x_1z_1+x_2z_2$. Compute it for $x=(1,2)$ and $z=(2,-1)$.

**Follow-up.** Show that $k(x,z)=(1+xz)^2$ for real scalars $x,z$ is a valid inner-product kernel.

### Worked solutions

**Fundamentals.** The value is $1\cdot2+2\cdot(-1)=0$. These two feature vectors are orthogonal.

**Follow-up.** Expand the square to $1+2xz+x^2z^2$. Each term is an inner product contribution from $\phi(x)=(1,\sqrt2x,x^2)$. For any finite inputs $x_i$ and coefficients $c_i$, the quadratic form of the Gram matrix equals $\lVert\sum_i c_i\phi(x_i)\rVert_2^2\ge0$, as follows by expanding the squared norm.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

The CS229 notes on generative learning algorithms and naive Bayes ([S02](source:S02)) and on support vector machines ([S03](source:S03)), and MIT 6.867 lectures 3 and 6 to 8 on maximum margin classification, kernels, and kernel optimization ([M03](source:M03), [M06](source:M06), [M07](source:M07), [M08](source:M08)), cover this chapter in course form. Schölkopf and Smola, *Learning with Kernels*, is the standard monograph on kernel methods; Rahimi and Recht, "Random features for large-scale kernel machines" (NeurIPS 2007), introduced random Fourier features. Cover and Hart, "Nearest neighbor pattern classification" (IEEE Trans. Information Theory, 1967), proves the factor-of-two bound; Ng and Jordan, "On discriminative vs. generative classifiers" (NeurIPS 2001), compares naive Bayes and logistic regression.
