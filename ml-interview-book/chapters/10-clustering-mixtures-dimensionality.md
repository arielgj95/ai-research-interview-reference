# Clustering, mixture models, EM, and dimensionality reduction

Suppose you plot delivery locations on a map and want three service zones. You can start with three depot locations, assign each delivery to the closest depot, and then move each depot to the middle of the deliveries assigned to it. Repeating those two steps gives a clustering algorithm. The example makes two questions visible right away. Why move each depot to the mean, and what happens if the starting depots are poorly chosen?

## K-means

### Objective and algorithm

Given points $x_1,\ldots,x_N\in\mathbb{R}^d$ and a number of clusters $K$, k-means seeks assignments $z_i\in\lbrace1,\ldots,K\rbrace$ and centroids $\mu_1,\ldots,\mu_K$ minimizing the within-cluster sum of squares

```math
J(z,\mu)=\sum_{i=1}^N\Vert x_i-\mu_{z_i}\Vert^2.
```

Lloyd's algorithm alternates two steps, each minimizing $J$ over one set of variables with the other fixed. The assignment step sets $z_i=\arg\min_k\Vert x_i-\mu_k\Vert^2$, assigning each point to its nearest centroid. The update step sets each centroid to the mean of its assigned points.

**Why the centroid is the mean.** Consider a nonempty cluster $S$ with $n_S$ points and mean $m=\frac1{n_S}\sum_{i\in S}x_i$. For a candidate representative $u$, write the error to each point as $x_i-u=(x_i-m)+(m-u)$. Squaring and summing gives

```math
\sum_{i\in S}\lVert x_i-u\rVert_2^2
=\sum_{i\in S}\lVert x_i-m\rVert_2^2+n_S\lVert m-u\rVert_2^2.
```

The cross term vanishes because $\sum_{i\in S}(x_i-m)=0$. The second term is zero at $u=m$ and positive for every other choice, proving uniqueness. An empty cluster has no mean to update. An implementation needs a separate rule, such as leaving its center in place or reseeding it. If the objective is instead the sum of absolute coordinate differences, each coordinate can be optimized on its own by a median. If the representative must be one of the observed points, the resulting problem is k-medoids.

**What convergence means.** For fixed centers, assigning each point to a nearest center cannot increase its squared distance. For fixed assignments, the equation above proves the mean update cannot increase the objective. Boundedness below shows that the objective values converge. For finite termination, more is needed. Use a rule that keeps a point in its current cluster whenever that cluster ties for nearest and retain the center of any empty cluster. After centers have been updated to the means of their nonempty clusters, any changed assignment then causes strict improvement. The next mean update lowers the objective further or leaves it equal. The objective after updating the centers depends only on the labeled partition, since an empty cluster contributes zero. There are finitely many labeled partitions, so only finitely many strict improvements are possible. The resulting assignments and centers are stable for these alternating steps. Stability gives no guarantee of a global optimum, and reseeding or resolving ties differently needs its own analysis.

**Nonconvexity.** In one dimension, take the points $\lbrace0,2,10,12,20,22\rbrace$ and $K=3$. The centroids $\lbrace1,11,21\rbrace$ give $J=6$, the global minimum. Starting instead from centroids $\lbrace0,2,10\rbrace$, the first assignment is $\lbrace0\rbrace$, $\lbrace2\rbrace$, $\lbrace10,12,20,22\rbrace$, and the update moves the third centroid to 16. The next assignment is unchanged (the point 10 is at distance 8 from centroid 2 and 6 from centroid 16), so the algorithm stops at $J=6^2+4^2+4^2+6^2=104$, more than seventeen times the optimum. Minimizing $J$ globally is NP-hard in general, even for $K=2$. Practitioners run several random initializations and keep the best.

**k-means++ initialization** (Arthur and Vassilvitskii, 2007) chooses the first centroid uniformly at random among the points and each subsequent one with probability proportional to its squared distance from the nearest centroid chosen so far, spreading centroids across the data. Its expected objective is within a factor $O(\log K)$ of the optimum before any Lloyd iterations, and it usually speeds convergence. If all nearest-center distances vanish before choosing $K$ seeds, all distinct locations are already covered. The laboratory uses unused sample indices for the remaining seeds and retains empty centers during updates.

**Cost.** Each iteration costs $O(NKd)$. Mini-batch k-means updates centroids from small random batches with decaying step sizes and scales to very large datasets; triangle-inequality bounds (Elkan's algorithm) skip most distance computations once centroids stabilize.

### What k-means assumes

The assignment rule partitions space into the Voronoi cells of the centroids: convex polyhedra separated by the perpendicular bisectors of centroid pairs. K-means can therefore represent only convex clusters. Two concentric rings, or two interleaved half-moons, cannot be separated by any placement of two centroids, because no pair of centroids induces a non-convex boundary. The squared-error objective also favours clusters of similar spatial extent: a small dense cluster next to a large diffuse one tends to have its boundary pushed into the large cluster. Squared distances make k-means sensitive to outliers, which can capture their own centroid or drag a centroid away. And because it uses Euclidean distance, k-means depends on feature scaling: standardize features or choose units deliberately. For unit-normalized embeddings, $\Vert x-\mu\Vert^2=2-2x^\top\mu$ when $\mu$ is also normalized, so k-means behaves like clustering by cosine similarity (spherical k-means renormalizes the centroids after each update).

### Choosing $K$ and evaluating clusters

The smallest achievable squared error can only go down as the number of clusters grows. If you allow one more center, you can still reproduce the old partition by making the extra center unused or splitting one cluster and copying its center. With $N$ centers for $N$ data points, giving every point its own center makes the error zero. This argument concerns the best possible result. A particular run of Lloyd's algorithm can stop at a poor solution and report a higher error than a better run with fewer centers. An **elbow plot** looks for a value of $K$ beyond which several additional centers do little to reduce error.

The **silhouette** measures how well a point fits into its assigned cluster. Let $a$ be its mean distance to the *other* points in its cluster. Compute its mean distance to each other cluster, then let $b$ be the smallest of those means. Its score is $s=(b-a)/\max(a,b)$. For the point 1 in $\lbrace0,1,2\rbrace$, with another cluster $\lbrace6,8\rbrace$, the first two distances are both 1, so $a=1$. The distances to the other cluster are 5 and 7, so $b=6$. The score is $5/6$. A negative score means the point is closer on average to a competing cluster. A singleton is conventionally assigned score zero, and this calculation needs at least two clusters. State the distance metric before comparing scores.

Other checks ask different questions. A gap statistic compares the observed within-cluster error with estimates from data sampled from a chosen reference distribution. With known categories, the adjusted Rand index compares which pairs of points the two assignments group together, adjusting for chance agreement. Normalized mutual information compares the information one assignment gives about the other. Both are insensitive to the numerical names of clusters. If you instead compare predicted labels one by one, match cluster names to class names first. In a product, also check whether the resulting clusters improve the decision they were made for.

### Change the center when the loss changes

For observations $0,1,8$ in one cluster, squared distance gives the mean $(0+1+8)/3=3$. For the sum of absolute distances, a median is optimal. To see the difference, at 1 the absolute loss is $1+0+7=8$, while at 3 it is $3+2+5=10$. For several coordinates and a sum of coordinatewise absolute distances, this argument applies separately to each coordinate. Use one median per coordinate. If the loss uses ordinary Euclidean length rather than its square or a sum of absolute coordinate differences, the minimizing point is called a **geometric median** and is generally different. If the chosen center must be an observed example, as it would when selecting a real photo or customer as a representative, choose a **medoid**. Test the candidate examples under the chosen distance and take the one with the smallest total distance to the others.

## Gaussian mixture models and EM

### The model

Suppose a dataset contains points from two overlapping groups. A **Gaussian mixture model** assumes that each point came from one of several Gaussian distributions, but the group identity is hidden. Let $K$ be the number of groups and $z$ the hidden group label of a single point $x$. To generate a point, first choose group $k$ with probability $\pi_k$, where $\pi_k\ge0$ and $\sum_k\pi_k=1$. Then draw $x$ from a Gaussian with mean $\mu_k$ and covariance $\Sigma_k$. The mean gives the center, while the covariance describes the spread and how the coordinates vary together. Write $\mathcal N(x\mid\mu_k,\Sigma_k)$ for that Gaussian's density at $x$. Sum over the possible group labels to get the density of an observed point:

```math
p(x)=\sum_{k=1}^K\pi_k\mathcal N(x\mid\mu_k,\Sigma_k).
```

For a particular observed point $x_i$, the numerator $\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)$ is the contribution of group $k$ to that sum. Bayes' rule divides it by the total, giving the **responsibility**, or posterior probability that group $k$ generated the point:

```math
r_{ik}=p(z_i=k\mid x_i)=
\frac{\pi_k\mathcal N(x_i\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_i\mid\mu_j,\Sigma_j)} .
```

Suppose the two groups have weights $1/4$ and $3/4$ and densities at the point of $0.6$ and $0.2$. Their contributions are both $0.15$. The observed density is $0.30$ and each responsibility is $0.15/0.30=1/2$. The group's density alone would have favored the first group. The mixing weights account for how frequently each group occurs before seeing the point.

### Why fitting is harder than for one Gaussian

The log-likelihood is $\ell(\theta)=\sum_i\log\sum_k\pi_k\mathcal{N}(x_i\mid\mu_k,\Sigma_k)$. The sum inside the logarithm couples the components, so setting derivatives to zero gives no closed form: the derivative with respect to $\mu_k$ is $\sum_ir_{ik}\Sigma_k^{-1}(x_i-\mu_k)$, which involves the responsibilities, which themselves depend on $\mu_k$. If the component labels were observed, the problem would split into $K$ separate Gaussian fits with closed-form solutions. EM exploits this by alternating between estimating the labels and fitting as if they were known.

### The EM updates

The **E-step** calculates each responsibility $r_{ik}$ using the current parameters. For fixed $i$, these numbers sum to one. In the **M-step** hold them fixed. If the component were known, observation $i$ would contribute its log density under that component and the log probability of selecting it. Weight each such contribution by $r_{ik}$ and sum. The objective to maximize is

```math
Q(\theta)=\sum_i\sum_k r_{ik}\left[
\log\pi_k+\log\mathcal N(x_i\mid\mu_k,\Sigma_k)
\right].
```

Write $N_k=\sum_i r_{ik}$. The mixing weights maximize $\sum_k N_k\log\pi_k$ subject to summing to one. For a component with $N_k>0$, the Lagrange multiplier condition is $N_k/\pi_k=c$. Summing $\pi_k=N_k/c$ gives $c=\sum_kN_k=N$. Hence $\pi_k=N_k/N$. Zero-count components can receive zero mass.

For a fixed positive-definite covariance, the mean of component $k$ minimizes the weighted sum of squared deviations in the inverse covariance metric. The derivative of that sum is $2\Sigma_k^{-1}\sum_i r_{ik}(\mu_k-x_i)$. Since $\Sigma_k$ is invertible, setting the derivative to zero gives $\mu_k=\sum_i r_{ik}x_i/N_k$ when $N_k>0$. The Hessian is positive definite, so it is the minimizer for any fixed positive-definite covariance.

To optimize the covariance, let $C_k=\sum_i r_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top$. Up to terms constant in $\Sigma_k$, minus twice the weighted Gaussian log-likelihood is $N_k\log\det\Sigma_k+\mathop{\mathrm{tr}}\nolimits (\Sigma_k^{-1}C_k)$. Express this in terms of the precision $P=\Sigma_k^{-1}$ to get $-N_k\log\det P+\mathop{\mathrm{tr}}\nolimits (PC_k)$. The differential in a symmetric direction $E$ is $-N_k\mathop{\mathrm{tr}}\nolimits (P^{-1}E)+\mathop{\mathrm{tr}}\nolimits (C_kE)$. For the log determinant, expand $\det(P+tE)=\det P\thinspace[1+t\mathop{\mathrm{tr}}\nolimits (P^{-1}E)+O(t^2)]$ by taking one perturbed column at a time. This gives the trace term after taking a logarithm. The stationary condition is $P^{-1}=C_k/N_k$. This is a minimum when $C_k$ is positive definite, because the second directional derivative of $-\log\det P$ is $\mathop{\mathrm{tr}}\nolimits (P^{-1}EP^{-1}E)=\Vert P^{-1/2}EP^{-1/2}\Vert_F^2>0$ for nonzero symmetric $E$. If the weighted data fail to span the space around the mean, $C_k$ can be singular. Then this update is outside the positive-definite parameter domain.

**Quick exercise.** In one dimension the two observations are 0 and 4. A component has responsibilities $3/4$ and $1/4$. Find its new mass, mean, and variance when the data set consists of just these two observations.

**Solution.** The count is $N_k=1$, so its new mixing weight is $1/2$. Its mean is $0\cdot3/4+4\cdot1/4=1$. The variance is $(3/4)(0-1)^2+(1/4)(4-1)^2=3$. The divisor is the total responsibility, because the update maximizes the weighted likelihood.

### Why EM increases the likelihood

For each observation $x_i$, take any probability mass function $q_i(z)$ over the possible component labels. Assume the observation has positive marginal likelihood. On the labels with $q_i(z)>0$, write

```math
\log p(x_i,z\mid\theta)=\log p(x_i\mid\theta)+\log p(z\mid x_i,\theta).
```

Subtract $\log q_i(z)$ and average under $q_i$. The marginal term is constant in $z$ and the remaining terms form minus a KL divergence. Thus, with zero weights omitted from the sums,

```math
\sum_z q_i(z)\log\frac{p(x_i,z\mid\theta)}{q_i(z)}
=\log p(x_i\mid\theta)-D_{\mathrm{KL}}\big(q_i\Vert p(\cdot\mid x_i,\theta)\big).
```

The KL is nonnegative, so the left side is a lower bound. If a positive weight lands where the posterior is zero, the KL is infinite and the lower bound is minus infinity. Posterior mass on a label omitted by $q_i$ does not invalidate the identity.

Let $\mathcal F(q,\theta)$ be the sum of these lower bounds. The E-step sets each $q_i$ to the posterior under the old parameters, making every divergence zero there. The M-step keeps $q$ fixed and increases $\mathcal F$. This is the same as increasing $Q(\theta)$ because the terms involving $\log q_i(z)$ are fixed. The resulting inequalities are

```math
\ell(\theta^{\mathrm{new}})\ge\mathcal F(q,\theta^{\mathrm{new}})
\ge\mathcal F(q,\theta^{\mathrm{old}})=\ell(\theta^{\mathrm{old}}).
```

The result establishes monotonicity for valid updates. It does not by itself ensure a finite maximizer, convergence of the parameters, or a particular rate. The next section shows how an unrestricted mixture can keep increasing the likelihood by shrinking one covariance toward a singular matrix.

### Degeneracies

**Singularities.** The GMM likelihood is unbounded. For an unconstrained mixture with at least two components, set $\mu_1=x_1$ and $\Sigma_1=s^2I$, and let the other components cover the remaining data with fixed, finite density. Then component 1's density at $x_1$ is $(2\pi s^2)^{-d/2}$, which tends to infinity as $s\to0$, while every other point's likelihood stays bounded below by the remaining components' contributions. The log-likelihood diverges to $+\infty$. The maximum-likelihood estimate does not exist; EM can collapse onto such a degenerate solution, especially with small clusters or duplicated points. These remedies change the objective: adding $\epsilon I$ to each covariance, placing a prior on the covariances (MAP-EM with an inverse-Wishart prior), or tying or restricting covariances (diagonal, spherical, shared). Detecting collapsing components and restarting them is a heuristic outside the objective. With a single Gaussian and a positive-definite empirical covariance, this route to an unbounded likelihood is unavailable. If the data lie in a lower-dimensional affine subspace, even a single full-covariance Gaussian can increase likelihood by collapsing variance in a direction perpendicular to that subspace.

**Label switching.** Permuting component labels leaves the likelihood unchanged, so a maximum with $K$ distinct components has $K!$ equivalent labelings. This matters for Bayesian inference by MCMC, where samples can jump between labelings, and for comparing fits across runs.

**K-means as a limit.** For a mixture with equal, fixed weights and a shared covariance $\sigma^2I$, a group's density at $x$ is proportional to $\exp(-\lVert x-\mu_k\rVert^2/(2\sigma^2))$. Divide all terms by the term for the nearest center. If that nearest center is unique, each other ratio tends to zero as $\sigma$ tends to zero because its squared distance is larger by a fixed positive amount. The nearest center gets responsibility one in the limit and the others get zero. The weighted mean update then averages the points assigned to that center, as in k-means. Equal nearest distances require a separate rule: with equal weights the probability is shared among the tied centers in this limit.

### EM beyond mixtures

EM applies whenever a latent-variable model has a tractable posterior over the latents given the data and a tractable complete-data maximization: hidden Markov models (the Baum-Welch algorithm, Chapter 48), factor analysis, probabilistic PCA, mixtures of experts, and learning with missing data under a missing-at-random assumption (Chapter 4). Variants include stochastic EM, online EM, and generalized EM, which only improves (rather than maximizes) $\mathcal{F}$ in the M-step.

## Principal component analysis

### Four derivations of the same answer

**Principal component analysis (PCA)** describes a cloud of points using fewer coordinate directions. Subtract the training mean vector from each point first, so that the centered points $x_i$ have mean zero. Stack those $N$ points as rows of a matrix $X\in\mathbb R^{N\times d}$, where $d$ is the original number of coordinates. Use $S=X^\top X/N$ for their empirical covariance here. Each entry $S_{ab}$ is the average product of centered coordinates $a$ and $b$. Using $1/(N-1)$ instead rescales the variances by the same factor and leaves the directions unchanged.

**Maximum variance.** Choose a unit direction $u$, meaning $u^\top u=1$. The scalar $u^\top x_i$ is the coordinate of point $i$ along that direction. Its average is zero, so its variance is the mean square. Write its square as $u^\top x_ix_i^\top u$, sum over the points and divide by $N$ to get $u^\top Su$. To see which direction wins, express $u=\sum_j a_jv_j$ in an orthonormal eigenbasis $v_j$ of $S$. Writing $\lambda_j$ for the eigenvalue corresponding to $v_j$ gives

```math
u^\top Su=\sum_j a_j^2\lambda_j,\qquad \sum_j a_j^2=1.
```

This is a weighted average of the eigenvalues with nonnegative weights. It is largest when all the weight is on an eigenvector with largest eigenvalue. For the next component, require $u$ to be perpendicular to the first, which sets its coefficient on the first vector to zero. The same argument chooses the largest remaining eigenvalue. If eigenvalues tie, the basis can rotate within the tied eigenspace.

**Minimum reconstruction error.** Put $k$ perpendicular unit directions into the columns of $U_k$. Project a point into this basis to get coordinates $U_k^\top x$, then reconstruct with $U_kU_k^\top x$. The vector that was discarded is perpendicular to the reconstruction. So the squared length of the original point is the sum of the squared lengths of the retained and discarded vectors. Since the original points stay fixed, minimizing discarded energy is equivalent to maximizing the energy in the retained directions. The mean projected energy is the sum of $u^\top S u$ over the $k$ selected directions. To see why the top $k$ are optimal, gather the squared eigenbasis coefficients of the directions by index $j$. Their total is $k$ and each index has weight at most one, since a unit vector has squared projection at most one onto an orthonormal subspace. The greatest value comes from putting weight one on the $k$ largest eigenvalues. In that basis the average squared reconstruction loss is the sum of the discarded eigenvalues.

**Best low-rank approximation.** Write $X=U\Sigma V^\top$, its singular value decomposition. Multiplying gives $X^\top X=V\Sigma^\top\Sigma V^\top$, since the relevant columns of $U$ are orthonormal. The columns of $V$ are therefore eigenvectors of the covariance and the eigenvalues are $\sigma_j^2/N$, where $\sigma_j$ is a singular value. The coordinates $XV_k=U_k^{(X)}\Sigma_k$ contain the top $k$ projections. Multiplying by $V_k^\top$ puts those coordinates back into the original space. The resulting product is the truncated SVD and, by the Eckart–Young theorem, minimizes the sum of squared entrywise errors over all matrices of rank at most $k$.

**Probabilistic PCA.** Assume $x=Wz+\mu+\epsilon$ with $z\sim\mathcal{N}(0,I_k)$ and $\epsilon\sim\mathcal{N}(0,\sigma^2I)$. The marginal is $\mathcal{N}(\mu,WW^\top+\sigma^2I)$, and its maximum-likelihood solution (Tipping and Bishop, 1999) has $W$ spanning the top $k$ eigenvectors, with $\sigma^2$ equal to the average of the discarded eigenvalues. As $\sigma^2\to0$ it recovers PCA. The probabilistic version gives a likelihood for model selection, handles missing data by EM, and generalizes to factor analysis, which allows a different noise variance per feature, $\epsilon\sim\mathcal{N}(0,\Psi)$ with diagonal $\Psi$.

### Computing PCA

Compute the SVD of the centered data matrix rather than the eigendecomposition of $X^\top X$: forming $X^\top X$ squares the condition number and loses small components to rounding (Chapter 1). Centering is essential; without it, the first "component" points toward the mean. For large matrices, randomized SVD or iterative methods (Lanczos, power iteration) compute only the leading components at cost roughly $O(Ndk)$. When $d\gg N$, as with images or genomics, the eigenvectors of the $N\times N$ Gram matrix $XX^\top$ give the same components ($u=X^\top v/\Vert X^\top v\Vert$), which is cheaper.

The explained variance ratio of component $j$ is $\lambda_j/\sum_i\lambda_i$, and the cumulative ratio guides the choice of $k$, for example keeping enough components for 95% of the variance, or looking for a gap in the eigenvalue spectrum (scree plot).

### Pitfalls

**Scaling.** PCA is not scale-invariant. A feature measured in larger units has larger variance and dominates the first component. Standardizing features (PCA on the correlation matrix) puts them on equal footing, which is appropriate when units are arbitrary and inappropriate when variances are meaningful and comparable.

**Variance is not relevance.** High-variance directions need not be predictive. In a classification problem where the classes differ along a low-variance direction, PCA can discard exactly the discriminative information. A simple counterexample: two classes separated by 1 unit along $x_2$, with large shared variance along $x_1$; the first principal component is $x_1$, which carries no class information. Supervised methods (LDA, partial least squares) target relevance directly.

**Decorrelated is not independent.** Principal components are uncorrelated. They are independent for jointly Gaussian data. Other distributions can have independent components too, but decorrelation alone does not establish it. For instance, a symmetric variable $U$ is uncorrelated with $U^2$ when the moments exist, although one determines the other.

**Whitening amplifies noise.** Whitening divides component $j$ by $\sqrt{\lambda_j}$. Components with tiny eigenvalues are often dominated by noise, and dividing by their small standard deviation amplifies that noise to unit variance. Truncating or regularizing ($\lambda_j+\epsilon$) before whitening avoids this.

**PCA and autoencoders.** A linear autoencoder with a $k$-dimensional bottleneck trained with squared error learns the span of the top $k$ principal components, although not necessarily the orthonormal components themselves (any invertible transformation within the subspace gives the same reconstruction) (Baldi and Hornik, 1989). Nonlinear autoencoders generalize PCA to curved manifolds (Chapter 22).

### Kernel PCA

Let $\phi(x)$ be a feature vector associated with an input, and let $k(x,z)=\langle\phi(x),\phi(z)\rangle$ give its inner products. We want principal components of the feature vectors without building them explicitly. First subtract their training mean $m=N^{-1}\sum_i\phi(x_i)$, and write $v_i=\phi(x_i)-m$. If $K_{ij}=k(x_i,x_j)$, expanding $\langle v_i,v_j\rangle$ subtracts the mean of row $i$ and of column $j$ and adds the overall mean. In matrix form the centered Gram matrix is $\tilde K=HKH$, with $H=I-\mathbf1\mathbf1^\top/N$ and $\mathbf1$ the column of $N$ ones.

Use the covariance operator $C=N^{-1}\sum_i v_i\langle v_i,\cdot\rangle$. It maps every vector into the span of the $v_i$, so an eigenvector with positive eigenvalue $\lambda$ lies in that span. To find one, take a unit eigenvector $a$ of $\tilde K$ with eigenvalue $\kappa>0$ and define $u=\kappa^{-1/2}\sum_i a_i v_i$. Its squared norm is $a^\top\tilde K a/\kappa=1$. Applying $C$ gives

```math
Cu=\frac{1}{N\sqrt\kappa}\sum_i v_i(\tilde K a)_i
=\frac{\kappa}{N}u.
```

Thus the feature-space eigenvalue is $\kappa/N$ under the divisor $N$. The component score of a new point is $\langle u,\phi(x)-m\rangle=\kappa^{-1/2}\sum_i a_i\langle v_i,\phi(x)-m\rangle$. Compute each inner product by expanding the two differences using the **training** mean. Re-centering around the test point or around a test batch changes the map. Null eigenvalues do not give unit feature-space directions under this construction. The price of avoiding explicit features is an $N\times N$ matrix and, for a dense decomposition, quadratic storage and cubic arithmetic. Mapping a feature-space reconstruction back to an original input is a separate problem.

## Independent component analysis

ICA assumes the observations are a linear mixture of statistically independent sources, $x=As$, and seeks an unmixing matrix $W\approx A^{-1}$ such that the components of $Wx$ are independent. The cocktail-party problem, separating speakers from several microphones, is the classic application. Second-order statistics cannot solve it: after whitening, any rotation of the whitened data is still white, so covariance determines $W$ only up to a rotation. ICA resolves the rotation using higher-order statistics, maximizing a measure of non-Gaussianity (kurtosis, or negentropy approximations in FastICA) of each recovered component, motivated by the central limit theorem: a mixture of independent non-Gaussian sources is closer to Gaussian than the sources themselves. For the same reason, ICA cannot separate Gaussian sources, since any rotation of independent Gaussians is again independent Gaussians. Sources are recovered only up to permutation and scaling. The maximum-likelihood derivation, with an assumed source density such as the logistic, gives a gradient update involving $\log|\det W|$ (CS229 notes on ICA, [S12](source:S12)).

## Other clustering methods

### Hierarchical clustering

**Agglomerative clustering** starts with each point in its own cluster and repeatedly merges the closest pair of clusters. A **dendrogram** draws those merges as branches. Cutting the diagram at a chosen distance gives a flat grouping. The rule that assigns a distance to a pair of clusters is called their **linkage**.

In single linkage, compare the closest two points from different clusters. In complete linkage, compare the farthest pair. In average linkage, average the distances over all cross-cluster pairs. For clusters $\lbrace0,2\rbrace$ and $\lbrace5,9\rbrace$ on a line, the four distances are 5, 9, 3 and 7. Single linkage uses 3, complete linkage uses 9, and average linkage uses $(5+9+3+7)/4=6$. Repeated short connections can make single linkage join otherwise separate groups through a chain of points. It gives the same hierarchy as connecting points by a minimum spanning tree and removing edges from longest to shortest, up to tie conventions.

Ward's linkage instead measures how much the combined cluster increases the within-cluster sum of squared distances to the mean. The two separate clusters have means 1 and 7 and errors 2 and 8. The combined mean is 4, with error $16+4+1+25=46$, so Ward's merge increases the error by $46-2-8=36$. The raw linkage height shown by software can use a rescaled version of that increase. The naive method rescans all remaining pairs after each merge, costing $O(N^3)$ across $N$ merges. Maintaining candidate distances and a priority queue can reduce this cost for supported linkages. Quadratic storage for a dense distance matrix remains a limit.

### Density-based clustering: DBSCAN

DBSCAN measures density within a radius. Choose a distance metric, a radius $\epsilon$, and a count $m$ called **MinPts**. In the convention used here, the neighborhood counts the point itself and includes points at distance exactly $\epsilon$. A **core point** has at least $m$ neighbors under that convention. Connect core points within $\epsilon$ of each other and use those connections to form cluster cores. A **border point** has too few close neighbors to be core but is within $\epsilon$ of a core point. A point that meets neither condition is **noise**. A border point can touch more than one cluster core. An implementation needs a tie convention, and such a point cannot join the two cores because it is not itself core.

Take one-dimensional points $0,0.2,0.4,0.75,2$, radius $0.4$ and $m=3$, using absolute distance. The first three points are core because each sees all three within the inclusive radius. The point 0.75 sees itself and 0.4, so it is border. The point 2 sees only itself and is noise. A single radius can struggle with clusters of very different density, or with a metric whose distances become similar in high dimensions. HDBSCAN studies a range of density thresholds and selects groups that persist across that range.

### Spectral clustering

Build a similarity graph with weights $W_{ij}$, for example $W_{ij}=\exp(-\Vert x_i-x_j\Vert^2/2\sigma^2)$ restricted to nearest neighbours, degrees $D_{ii}=\sum_jW_{ij}$, and the graph Laplacian $L=D-W$. For any vector $f$,

```math
f^\top Lf=\tfrac12\sum_{i,j}W_{ij}(f_i-f_j)^2,
```

which is small when $f$ is nearly constant on strongly connected points. $L$ is PSD, and the multiplicity of its zero eigenvalue equals the number of connected components, with indicator vectors of the components as eigenvectors. For two clusters, a normalized cut scores the weight of edges between clusters relative to each side's total degree. Optimizing over discrete assignments is generally hard. Relaxing to real values gives the generalized eigenproblem $Lf=\lambda Df$ under the degree normalization described below. The second eigenvector gives a one-dimensional coordinate for each point on a connected graph with positive degrees. Choose a cut on those coordinates to obtain a discrete split. In general, spectral clustering computes the bottom $K$ eigenvectors of a normalized Laplacian, uses their rows as new coordinates for the points, and runs k-means there. Points on the same ring are connected through chains of near neighbours, so they share embedding coordinates, and spectral clustering separates the rings that defeat k-means. Its cost is dominated by the eigendecomposition, manageable for sparse nearest-neighbour graphs. Chapter 49 develops graph Laplacians further.

## Nonlinear embeddings and visualization

**Manifold learning.** If data lie near a low-dimensional curved manifold, linear projections cannot unfold it: PCA of a "Swiss roll" collapses its layers. Isomap estimates geodesic distances along the manifold as shortest paths in a nearest-neighbour graph and embeds them with classical multidimensional scaling. Locally linear embedding reconstructs each point from its neighbours and finds low-dimensional coordinates preserving those reconstruction weights. Laplacian eigenmaps use the spectral embedding above.

**t-SNE.** t-SNE (van der Maaten and Hinton, 2008) converts distances into neighbour probabilities and matches them. In the input space, $p_{j\mid i}\propto\exp(-\Vert x_i-x_j\Vert^2/2\sigma_i^2)$, with each $\sigma_i$ set by binary search so that the distribution's perplexity, $2^{H(p_{\cdot\mid i})}$, equals a user-chosen value (typically 5 to 50), an effective number of neighbours that adapts to local density; these are symmetrized to $p_{ij}$. In the embedding, $q_{ij}\propto(1+\Vert y_i-y_j\Vert^2)^{-1}$, a Student-$`t`$ kernel with one degree of freedom. The embedding minimizes $D_{\mathrm{KL}}(P\Vert Q)$ by gradient descent. The heavy-tailed kernel addresses the crowding problem: in two dimensions there is not enough room to place all moderately distant neighbours at the right distances, and a heavy tail lets moderately dissimilar points sit far apart in the embedding without large penalty, which produces well-separated clusters. Because the KL divergence is computed with $P$ first, missing a true neighbour (large $p_{ij}$, small $q_{ij}$) is heavily penalized while placing non-neighbours close is cheap, so t-SNE preserves local structure well and global structure poorly. Distances between clusters, cluster sizes, and densities in a t-SNE plot are not meaningful, and different perplexities or seeds give different pictures.

**UMAP** builds a fuzzy nearest-neighbour graph and optimizes a cross-entropy between graph memberships in input and embedding spaces with a different kernel. It is faster, scales better, often preserves more global structure than t-SNE, and supports embedding new points, but its pictures carry the same caveats. Both are tools for visualization and exploration, not for drawing quantitative conclusions about cluster relationships.

## Random projections

The Johnson-Lindenstrauss lemma states that $N$ points in any dimension can be mapped into $k=O(\epsilon^{-2}\log N)$ dimensions while preserving all pairwise distances within a factor $1\pm\epsilon$, and a random linear map achieves this with high probability. For a matrix $R\in\mathbb{R}^{k\times d}$ with independent $\mathcal{N}(0,1/k)$ entries and a fixed vector $v$, each coordinate of $Rv$ is $\mathcal{N}(0,\Vert v\Vert^2/k)$, so $\Vert Rv\Vert^2$ is $\Vert v\Vert^2/k$ times a $\chi^2_k$ variable, with mean $\Vert v\Vert^2$ and relative fluctuations of order $1/\sqrt k$. A chi-squared tail bound gives $P\big(|\Vert Rv\Vert^2-\Vert v\Vert^2|>\epsilon\Vert v\Vert^2\big)\le2e^{-k(\epsilon^2/2-\epsilon^3/3)/2}$, and a union bound over the $\binom N2$ difference vectors yields the lemma. The striking feature is that $k$ depends on the number of points, not on the original dimension. Random projections are used for fast approximate nearest neighbours, sketching, randomized SVD (Chapter 1), and compressing gradients.

## Matrix factorization

Low-rank factorization generalizes PCA. Nonnegative matrix factorization approximates a nonnegative matrix as $X\approx WH$ with $W,H\ge0$, which yields additive, parts-based representations (topics in documents as nonnegative combinations of words); it is solved by multiplicative updates or alternating nonnegative least squares, and it is nonconvex with non-unique solutions. Matrix completion recovers a low-rank matrix from a subset of its entries, the model behind collaborative filtering: approximate a user-item rating matrix by $UV^\top$, fitting only observed entries with regularization, by alternating least squares or SGD (Chapter 54). Low-rank structure also appears inside deep learning: LoRA adapters, compression of weight matrices, and the effective rank of representations (Chapters 35 and 45).

## Self-organizing maps

A self-organizing map (SOM; Kohonen, 1982) is a vector quantiser whose prototypes are arranged on a fixed low-dimensional grid, usually two-dimensional, and trained so that units that are neighbours on the grid have similar prototypes. The result is a discrete, topology-preserving map from the data space to the grid, used for visualising high-dimensional data, for exploratory clustering, and historically in speech, process monitoring and document maps (WEBSOM). It appears on Amazon's list of unsupervised topics and is asked mainly as "what is it and how does it differ from k-means?".

**The algorithm.** Let the map have units $j=1,\dots,M$ with fixed grid coordinates $r_j\in\mathbb R^2$ and prototypes $w_j\in\mathbb R^d$. For an input $x$, the **best-matching unit** is $c(x)=\arg\min_j\lVert x-w_j\rVert$. The online update moves the winner *and its grid neighbours* towards $x$:

```math
w_j\leftarrow w_j+\eta(t)\thinspace h_{c(x),j}(t)\thinspace(x-w_j),\qquad h_{cj}(t)=\exp\left(-\frac{\lVert r_c-r_j\rVert^2}{2\sigma(t)^2}\right),
```

with a learning rate $\eta(t)$ and a neighbourhood width $\sigma(t)$ that both decrease over training. The **batch SOM** replaces the stochastic update by a fixed-point iteration: assign every point to its best-matching unit, then set each prototype to the neighbourhood-weighted mean $w_j=\sum_ih_{c(x_i),j}x_i/\sum_ih_{c(x_i),j}$. It has no learning rate and converges faster.

**Relation to k-means.** If $h_{cj}=\mathbb 1[c=j]$ (zero neighbourhood width), the online SOM is online k-means and the batch SOM is exactly Lloyd's algorithm. The neighbourhood is what produces the ordering: early in training, with a wide neighbourhood, all prototypes move together and the map unfolds into the data like an elastic net; as $\sigma$ shrinks, the units specialise and the quantisation error approaches that of k-means with the same number of prototypes. The map thus trades a little quantisation error for topological order.

**What it optimises, and what it does not.** With a fixed neighbourhood width, the batch SOM decreases the energy $E=\sum_i\sum_jh_{c(x_i),j}\lVert x_i-w_j\rVert^2$ if the winner is redefined as the unit minimising the neighbourhood-weighted distortion $\sum_jh_{cj}\lVert x-w_j\rVert^2$ (Heskes, 1999). The original algorithm, with the plain nearest-prototype winner, has no energy function for continuous input distributions (Erwin, Obermayer and Schulten, 1992), so its convergence is not guaranteed by a descent argument; in one dimension its ordering properties have been proved, in higher dimensions mainly studied empirically. Two quality measures are standard: the **quantisation error**, the mean distance from points to their best-matching prototype, and the **topographic error**, the fraction of points whose best and second-best matching units are not adjacent on the grid. A **U-matrix** (unified distance matrix) displays, for each unit, the average distance between its prototype and those of its grid neighbours; ridges of large distance separate clusters, which is how SOMs are used for clustering without choosing $K$ in advance.

**Magnification.** The density of prototypes does not equal the data density: for a one-dimensional map, the prototype density is asymptotically proportional to $p(x)^{2/3}$ (Ritter and Schulten, 1986), against $p(x)^{1/3}$ for a one-dimensional k-means quantiser minimising squared error. Both under-represent dense regions relative to the data, so a SOM is a distorted picture of the density. This is one reason SOM visualisations should not be read as density plots.

**Alternatives.** Neural gas (Martinetz and Schulten, 1991) ranks prototypes by distance to the input instead of using a fixed grid, has an energy function and quantises better, but gives no map; growing neural gas adds units and edges as needed and learns the topology. For visualisation, t-SNE and UMAP (above) usually preserve local neighbourhoods better and need no grid, but they do not give prototypes, so they cannot assign a new point to a unit without additional machinery; generative topographic mapping (Bishop, Svensén and Williams, 1998) is a probabilistic counterpart of the SOM with a likelihood. In an interview, the precise answer to "SOM or k-means?" is that a SOM is k-means with an additional ordering constraint, useful when the arrangement of the prototypes is itself the output.

### Laboratory: unfolding a curved strip

The data lie on three quarters of a cylinder surface in $\mathbb R^3$ (a curved strip parameterised by its angle $t$ and its height). A $20\times3$ batch SOM should lay its long axis along $t$. The laboratory compares it with k-means with 60 centres and varies the initial neighbourhood width.

```python
import numpy as np
# Laboratory: a self-organizing map on a curved strip in 3-D, compared with k-means of the same size.
som_rng = np.random.default_rng(1001)
som_t = som_rng.uniform(0, 1.5 * np.pi, 3000)                         # a curved strip (three quarters of a cylinder)
som_X = np.c_[np.cos(som_t), som_rng.uniform(-0.3, 0.3, 3000), np.sin(som_t)]
som_grid = np.array([(i, j) for i in range(20) for j in range(3)], float)   # a 20 x 3 map

def som_train(X, grid, epochs, rng, sigma0=10.0, sigmaT=0.3):
    """Batch SOM: each epoch, assign points to their best-matching unit, then set every prototype to the
    neighbourhood-weighted mean of the data. With sigma -> 0 this is exactly a k-means (Lloyd) step."""
    W = X[rng.choice(len(X), len(grid), replace=False)].copy()
    g2 = ((grid[:, None, :] - grid[None, :, :]) ** 2).sum(-1)        # squared grid distances between units
    for e in range(epochs):
        sigma = sigma0 * (sigmaT / sigma0) ** (e / max(1, epochs - 1))  # exponential shrinking of the neighbourhood
        bmu = ((X[:, None, :] - W[None]) ** 2).sum(-1).argmin(1)
        H = np.exp(-g2[bmu] / (2 * sigma ** 2))                      # n x units neighbourhood weights
        W = (H.T @ X) / H.sum(0)[:, None]
    return W

def som_errors(X, W, grid):
    d = ((X[:, None, :] - W[None]) ** 2).sum(-1)
    order = np.argsort(d, 1)
    qe = np.sqrt(d[np.arange(len(X)), order[:, 0]]).mean()        # quantisation error
    adjacent = np.abs(grid[order[:, 0]] - grid[order[:, 1]]).max(1) <= 1
    return qe, 1 - adjacent.mean()                                    # topographic error: 1st and 2nd BMU not neighbours

def som_kmeans(X, k, rng, iters=100):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        a = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[a == j].mean(0) if np.any(a == j) else C[j] for j in range(k)])
    return C

som_W = som_train(som_X, som_grid, 40, np.random.default_rng(1002))
som_qe, som_te = som_errors(som_X, som_W, som_grid)
km_C = som_kmeans(som_X, len(som_grid), np.random.default_rng(1003))
km_qe, km_te = som_errors(som_X, km_C, som_grid)                     # k-means units have no grid: arbitrary order
print(f"SOM 20x3: quantisation error {som_qe:.3f}, topographic error {som_te:.3f}")
print(f"k-means 60: quantisation error {km_qe:.3f}, topographic error with arbitrary grid {km_te:.3f}")
# Does the map's long axis follow the spiral parameter? Rank correlation between grid column and t.
from scipy.stats import spearmanr
bmu = ((som_X[:, None, :] - som_W[None]) ** 2).sum(-1).argmin(1)
print(f"Spearman correlation of map coordinate with position along the strip: {abs(spearmanr(som_grid[bmu, 0], som_t)[0]):.3f}")
for s0 in (5.0, 0.3):                                                # smaller initial neighbourhoods
    Ws = som_train(som_X, som_grid, 40, np.random.default_rng(1002), sigma0=s0)
    bs = ((som_X[:, None, :] - Ws[None]) ** 2).sum(-1).argmin(1)
    print("initial sigma %.1f: quantisation %.3f, topographic %.3f, rank correlation %.3f" % (
        s0, *som_errors(som_X, Ws, som_grid), abs(spearmanr(som_grid[bs, 0], som_t)[0])))
```

The SOM's quantisation error (0.082) is almost that of k-means with the same number of prototypes (0.081); its topographic error is 0.000, and the grid coordinate of a point's best-matching unit has rank correlation 0.998 with its position $t$ along the strip, so the map has unfolded the strip. The k-means centres have no grid, so their "topographic error" against an arbitrary arrangement is 0.938, which only confirms that the order is what the SOM adds. The width of the initial neighbourhood decides whether the unfolding happens. Starting from $\sigma_0=10$, half the length of the map, all units first move together; starting from $\sigma_0=5$, the map folds (rank correlation 0.411, topographic error 0.028), because parts of it organise separately before the global order is established and are then frozen by the shrinking neighbourhood; starting from $\sigma_0=0.3$ it is essentially k-means, with topographic error 0.936. The quantisation error hardly distinguishes the three runs, so it cannot be used to tune the schedule; the topographic error and inspection can.

## Anomaly detection: density, isolation, and novelty

Clustering asks which observations belong together; anomaly detection asks which observations are unusual under a specified notion of normality. Those questions need not agree. A small coherent cluster can be a legitimate minority population, while an extreme point on a high-density manifold may matter operationally. Distinguish **outlier detection**, where the training set may already contain anomalies, from **novelty detection**, where a model of normal training data scores future observations. Also distinguish statistical rarity from the business label "fraud": common fraud can be statistically ordinary, and a rare valuable customer can be an outlier without being an error.

### Isolation Forest

An isolation tree repeatedly chooses a feature and a split uniformly between the minimum and maximum of that feature among the current observations. Isolated points tend to need fewer splits before reaching a singleton or a small terminal leaf. Averaging path lengths across trees reduces randomness. With subsample size $\psi$, a conventional score is

```math
s(x)=2^{-\mathbb{E}[h(x)]/c(\psi)},\qquad
c(m)=2H_{m-1}-\frac{2(m-1)}m\quad(m>2),
```

with $c(2)=1$ and $c(1)=0$. The normalization comes from the expected unsuccessful-search path length in a random binary search tree. When a leaf still contains several observations because a depth limit was reached, add the corresponding expected remaining path length. Short paths give scores near one in this convention. Library APIs may reverse or shift the score, so do not confuse a ranking score with a binary prediction.

The method avoids fitting a full multivariate density and is practical on large tables with moderate subsamples. Its feature-aligned splits introduce geometric biases, and irrelevant dimensions dilute useful splits. Duplicated observations, categorical codes treated as ordered numbers, and anomalous clusters with enough internal mass can change what gets isolated. The contamination parameter commonly selects a decision threshold; it is not a known physical prevalence inferred by the forest. Evaluate score stability across seeds and subsamples, and examine slices rather than accepting the top-ranked examples as ground truth. The primary construction is Liu, Ting, and Zhou, [Isolation Forest](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf) (ICDM 2008).

### Local outlier factor

A global density threshold can flag every member of a sparse legitimate cluster while missing a point that is unusual relative to its dense neighborhood. Local outlier factor (LOF) compares densities locally. Let $k\text{-dist}(o)$ be the distance from $o$ to its k-th nearest neighbor and define

```math
\mathrm{reach}_k(x,o)=\max\lbrace k\text{-dist}(o),d(x,o)\rbrace ,\qquad
\mathrm{lrd}_k(x)=\left(\frac1{|N_k(x)|}
\sum_{o\in N_k(x)}\mathrm{reach}_k(x,o)\right)^{-1}.
```

Then $`\mathrm{LOF}_k(x)`$ is the average of $`\mathrm{lrd}_k(o)/\mathrm{lrd}_k(x)`$ over neighbors $o$. A value near one indicates density comparable to neighbors; a substantially larger value indicates lower local density. Reachability distance prevents tiny pairwise distances inside a cluster from producing arbitrarily large density estimates.

The neighborhood size sets the scale of "local": too small is noisy; too large merges populations. Distances need meaningful feature scaling, and high-dimensional distance concentration can make all neighborhoods similar. Duplicates can create zero reachability distances that require implementation care. Some implementations distinguish scoring the training set from scoring new points; explicitly select novelty mode where required. The primary definition is Breunig et al., [LOF: Identifying Density-Based Local Outliers](https://sigmodrecord.org/2000/06/07/lof-identifying-density-based-local-outliers/) (SIGMOD 2000).

### One-class SVM

A one-class SVM learns a high-score region in feature space that contains most of the training distribution. One common primal is

```math
\min_{w,\rho,\xi}\frac12\Vert w\Vert ^2+\frac1{\nu n}\sum_i\xi_i-\rho,
\qquad w^\top\phi(x_i)\ge\rho-\xi_i,\quad\xi_i\ge0.
```

Its decision score is $w^\top\phi(x)-\rho$. The dual has coefficients $0\le\alpha_i\le1/(\nu n)$ and $\sum_i\alpha_i=1$, so kernel evaluations replace explicit $\phi$. Under the usual nondegeneracy conditions, $\nu$ bounds the training outlier fraction from above and the support-vector fraction from below; it is not a guarantee about future anomaly prevalence. With an RBF kernel, a very short length scale can wrap small regions around individual observations, while a long length scale can erase local structure. Scaling, kernel bandwidth, and contamination of the normal training set are consequential. Kernel storage and optimization also limit sample size. See Schölkopf et al., *Estimating the Support of a High-Dimensional Distribution* (Neural Computation 2001), and their earlier [Support Vector Method for Novelty Detection](https://proceedings.neurips.cc/paper/1999/hash/8725fb777f25776ffa9076e44fcfd776-Abstract.html).

### Choose a score, then choose a decision

Reconstruction error from PCA or an autoencoder is another baseline. It detects deviation from the learned low-dimensional structure, not every low-density observation: an extreme point along a retained principal direction can have zero reconstruction error. Conversely, a subtle deviation in a discarded direction can score highly. A Gaussian Mahalanobis score additionally penalizes large standardized distances in the retained directions, but relies on a usable covariance model. Estimate covariance robustly if training outliers are a concern; an outlier-inflated covariance can hide the same outliers it should detect.

**Worked failure case.** Suppose normal observations lie near the horizontal axis. A point far to the right on that axis has little PCA reconstruction error, while a point moderately above the origin has a larger error. Neither ranking is universally right. The first may be implausible under the along-axis distribution; the second violates the subspace structure. State which alternative the detector is meant to find.

When labels exist, choose a threshold on validation data for a relevant constraint: false alerts per day, precision at a review budget, recall for a known incident type, or expected cost. With extremely rare anomalies, a high ROC AUC can coexist with unusable precision. Avoid tuning a threshold on the final test anomalies. When labels do not exist, synthetic injected anomalies test only the injection mechanism, and retrospective expert review should include a random sample of low-score examples to estimate what the detector missed. Time-based incident splits and event-level rather than row-level metrics prevent repeated measurements of one incident from dominating the result. Report detection delay and alert clustering when the task is operational monitoring.

### Laboratory: a subspace detector's blind spot

```python
def anomaly_depth_checks():
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    gen = np.random.default_rng(1010)
    normal = np.c_[np.linspace(-2, 2, 201), np.zeros(201)]
    probe = np.array([[20., 0.], [0., 1.]])
    model = PCA(n_components=1).fit(normal)
    error = ((probe-model.inverse_transform(model.transform(probe)))**2).sum(1)
    assert np.allclose(error, [0, 1])
    train = gen.normal(0, 0.3, (200, 2))
    points = np.array([[0., 0.], [6., 6.]])
    forest = IsolationForest(random_state=10).fit(train)
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(train)
    support = OneClassSVM(gamma=1., nu=0.05).fit(train)
    for detector in (forest, lof, support):
        # These APIs use larger scores for more normal observations.
        assert detector.score_samples(points)[0] > detector.score_samples(points)[1]
    print("anomaly depth: reconstruction blind spot and three scoring conventions passed")
anomaly_depth_checks()
```

## Density estimation, association rules and label-efficient learning

Three classical topics fill out the unsupervised and data-efficient toolkit and appear regularly in breadth interviews: kernel density estimation, association-rule mining, and active learning. Each has one central quantitative idea, which this section derives.

### Kernel density estimation and the bandwidth trade-off

Given samples $x_1,\ldots,x_n$ from an unknown density $f$, the kernel density estimate with kernel $K$ (a symmetric density, often Gaussian) and bandwidth $h$ is

```math
\hat f_h(x)=\frac1{nh}\sum_{i=1}^nK\Big(\frac{x-x_i}{h}\Big).
```

It places a small bump on every observation. The bandwidth controls a bias-variance trade-off that can be computed explicitly. A Taylor expansion of $f$ around $x$ gives

```math
\mathbb E[\hat f_h(x)]-f(x)\approx\frac{h^2}{2}\sigma_K^2f''(x),\qquad
\mathrm{Var}[\hat f_h(x)]\approx\frac{f(x)}{nh}\int K(u)^2\thinspace du,
```

where $\sigma_K^2$ is the kernel's variance. Bias grows like $h^2$, because a wide kernel smooths away curvature; variance falls like $1/(nh)$, because a wide kernel averages more points. Minimizing the integrated mean-squared error balances $h^4$ against $1/(nh)$ and gives $h^\ast\propto n^{-1/5}$, with error decreasing like $n^{-4/5}$, slower than the $n^{-1}$ rate of a correctly specified parametric model. For a Gaussian reference density, the optimal bandwidth is Silverman's rule $h=1.06\thinspace\hat\sigma n^{-1/5}$. It works well for unimodal data and oversmooths multimodal data, where cross-validation of the held-out log-likelihood is safer.

In $d$ dimensions the same analysis gives error decreasing like $n^{-4/(4+d)}$. Halving the error therefore requires multiplying the sample size by $2^{(4+d)/4}$: about 2.4 in one dimension but about 11 in ten dimensions, which is the curse of dimensionality in its plainest form. Kernel density estimates are therefore used in low dimensions: visualizing distributions, smoothing histograms, estimating densities for anomaly scores on a few features, and as building blocks (mean-shift clustering climbs the gradient of a KDE). In high dimensions, density estimation is done with parametric or neural models, or in a learned low-dimensional feature space.

### Association rules: support, confidence and lift

Market-basket analysis looks for rules $A\Rightarrow B$ between sets of items in transactions. Three quantities summarize a rule. Support is the fraction of transactions containing both, $P(A\cap B)$. Confidence is $P(B\mid A)$. Lift is

```math
\mathrm{lift}(A\Rightarrow B)=\frac{P(B\mid A)}{P(B)}=\frac{P(A\cap B)}{P(A)P(B)}.
```

If 40 of 100 baskets contain bread, 25 contain butter and 20 contain both, the rule bread $\Rightarrow$ butter has support 0.2, confidence 0.5 and lift 2: buying bread doubles the probability of buying butter relative to the base rate. Confidence alone is misleading when the consequent is popular. If 90 percent of baskets contain milk, a rule with confidence 0.9 toward milk has lift 1 and carries no information. Lift, or a statistical test of independence, separates association from popularity, and neither establishes that one purchase causes the other.

The Apriori algorithm finds all itemsets above a minimum support efficiently using one property: support is anti-monotone, because any superset of an itemset occurs in at most as many transactions. If {bread, jam} is infrequent, no superset containing it needs to be counted. Apriori therefore grows itemsets one item at a time, keeping only candidates whose subsets are all frequent; FP-growth avoids candidate generation by compressing transactions into a prefix tree. In modern recommender systems these rules are largely replaced by learned embeddings (Chapter 54), but they remain useful as interpretable baselines and for "frequently bought together" features with explicit thresholds.

### Active learning: when choosing labels saves them

Active learning lets the learner choose which unlabelled examples to send for labelling. The best-known illustration is a threshold classifier on the line: labels are 0 below an unknown threshold and 1 above it. With passively sampled labels, locating the threshold to accuracy $\varepsilon$ requires on the order of $1/\varepsilon$ labels, since the learner must wait for samples to land near the threshold. Actively, binary search over a pool of unlabelled points finds it with $\lceil\log_2(1/\varepsilon)\rceil$ labels: about 10 instead of about 1,000 for $\varepsilon=10^{-3}$. Such exponential savings exist for some hypothesis classes and noise conditions, and disagreement-based theory characterizes when; with substantial label noise or classes without such structure, the savings shrink to constant factors.

Practical strategies include uncertainty sampling, which queries the examples the current model is least sure about (smallest margin between the top two classes, or highest predictive entropy); query by committee, which queries where an ensemble disagrees; and expected model change or error reduction, which are more expensive. Batch settings, where a hundred labels are requested at once, need diversity, since the hundred most uncertain examples are often near-duplicates; core-set selection or clustering the uncertain pool addresses this.

Three cautions explain why active learning often disappoints in practice. The labelled set is no longer a random sample, so estimates of accuracy computed on it are biased, and models trained on it can be biased toward the decision boundary; importance weighting by the query probability corrects estimates at a cost in variance. Uncertainty estimates of a model trained on very few labels are poor, so early queries can be uninformative (the cold-start problem). And with strong pretrained representations, random sampling is a hard baseline; reported gains must be measured against it at equal labelling cost, with the evaluation set sampled independently of the query strategy.

### A worked question: designing a labelling budget

An interviewer asks how to spend a budget of 5,000 labels for a new content-moderation classifier with a rare positive class (about 1 percent). Random sampling would yield about 50 positives, too few to train or evaluate well. A defensible plan reserves an independent random sample for evaluation, possibly stratified by a weak signal such as keyword matches, with weights that keep the evaluation estimate unbiased. The remaining budget goes to a classifier trained on a seed set and queried by uncertainty, with batches diversified by embedding clusters, and with a small fraction of random queries to detect regions the model is confidently wrong about. Progress is measured on the held-out evaluation sample, never on the actively chosen labels. The answer should also cover label quality: multiple annotators on a subset to measure agreement, because label noise limits what any selection strategy can achieve.

### Executable checks

```python
# Density, association-rule and active-learning checks.
def classical_unsupervised_checks():
    import numpy as np
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    n = 2000
    grid = np.linspace(-4, 4, 801)
    def mise(h, reps=30):
        errs = []
        for _ in range(reps):
            x = rng.normal(size=n)
            fhat = norm.pdf((grid[:, None] - x[None, :]) / h).mean(1) / h
            errs.append(np.sum((fhat - norm.pdf(grid))**2) * (grid[1] - grid[0]))
        return np.mean(errs)
    h_silverman = 1.06 * n**(-.2)
    hs = h_silverman * np.array([.25, .5, 1., 2., 4.])
    errors = [mise(h) for h in hs]
    assert int(np.argmin(errors)) == 2                           # Silverman's rule is best on this grid
    assert abs(2**(5 / 4) - 2.38) < .01 and abs(2**(14 / 4) - 11.3) < .05   # data factor to halve error
    support, conf, lift = .20, .20 / .40, (.20 / .40) / .25
    assert np.isclose(support, .2) and np.isclose(conf, .5) and np.isclose(lift, 2)
    threshold = .3141; pool = np.sort(rng.uniform(size=1000))
    lo, hi, queries = 0, len(pool) - 1, 0
    while lo < hi:
        mid = (lo + hi) // 2; queries += 1
        if pool[mid] >= threshold: hi = mid
        else: lo = mid + 1
    assert pool[lo] >= threshold and (lo == 0 or pool[lo - 1] < threshold) and queries <= 10
    print('Unsupervised: MISE by bandwidth multiple', np.round(errors, 6), 'active queries', queries)
classical_unsupervised_checks()
```

The bandwidth comparison is a seeded simulation over a grid of bandwidths around Silverman's value; it supports, rather than proves, the asymptotic formula.

## Theory for unsupervised learning in high dimensions

A clustering method can work in a simple example and fail when the data has many coordinates. The next results ask how much of the failure follows from the algorithm and how much follows from the data. A seeding guarantee concerns the expected cost across random starts. A spectral guarantee needs a graph with specific properties. A sample principal component can follow noise when there are too few observations per feature.

### What k-means++ guarantees

**Theorem (Arthur and Vassilvitskii 2007).** Let $\phi^\ast$ be the optimal $k$-means cost. The seeds chosen by $D^2$ sampling, before any Lloyd iteration, have expected cost at most $8(\ln k+2)\phi^\ast$.

*Proof sketch.* Consider the optimal clusters. The first seed is uniform; if it falls in an optimal cluster $A$, the expected cost of $A$ with that seed as its centre is exactly twice $A$'s optimal cost, because for any point set $\mathbb E_{a\in A}\sum_{x\in A}\Vert x-a\Vert^2=2\sum_{x\in A}\Vert x-\mu_A\Vert^2$. A later seed is drawn with probability proportional to its squared distance from the current seeds; conditioned on falling in a not-yet-covered optimal cluster, the cost of that cluster becomes at most 8 times its optimum in expectation, a calculation that uses the triangle inequality to compare each point's current distance with its distance to the new seed. The remaining work is to show that $D^2$ sampling hits uncovered clusters often enough: clusters that are still uncovered carry a large share of the current cost, so they are sampled with correspondingly large probability, and an induction over the number of uncovered clusters accumulates a harmonic sum, which is the $\ln k$ factor. $\square$ The bound is on the seeds, not on the final Lloyd solution; Lloyd's iterations can only lower the cost. Uniform seeding has no such guarantee: placing two seeds in one well-separated cluster and none in another leaves a cost that no Lloyd iteration repairs. The guarantee is also tight up to constants in the worst case, and $k$-means remains NP-hard even in the plane (Mahajan, Nimbhorkar and Varadarajan 2009), so no polynomial algorithm is expected to find the global optimum in general.

```python
import numpy as np, math
from threadpoolctl import threadpool_limits

# k-means++ seeding against uniform seeding: cost of the seeds alone and after Lloyd's algorithm.
def cl_seed(X, K, g, plus):
    C = [X[g.integers(len(X))]]
    for _ in range(K - 1):
        d2 = np.min(((X[:, None, :] - np.array(C)[None]) ** 2).sum(-1), axis=1)
        C.append(X[g.choice(len(X), p=d2 / d2.sum())] if plus else X[g.integers(len(X))])
    return np.array(C)
def cl_lloyd(X, C, iters=100):
    z_old = None
    for _ in range(iters):
        z = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        if z_old is not None and np.array_equal(z, z_old): break
        z_old = z
        C = np.array([X[z == k].mean(0) if np.any(z == k) else C[k] for k in range(len(C))])
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1).sum()
def cl_kmeanspp(seed=1001, K=25, reps=40):
    g = np.random.default_rng(seed)
    centres = g.uniform(-20, 20, (K, 2))
    X = np.concatenate([c + g.standard_normal((80, 2)) for c in centres])
    opt = cl_lloyd(X, centres.copy())                                 # Lloyd started at the true centres
    res = {True: [], False: []}
    for r in range(reps):
        for plus in (True, False):
            C = cl_seed(X, K, g, plus)
            seed_cost = ((X[:, None, :] - C[None]) ** 2).sum(-1).min(1).sum()
            res[plus].append((seed_cost / opt, cl_lloyd(X, C) / opt))
    for plus in (True, False):
        a = np.array(res[plus])
        print(f'{"k-means++" if plus else "uniform  "} seeding, K={K}: seed cost / reference mean {a[:,0].mean():.2f}; '
              f'after Lloyd mean {a[:,1].mean():.3f}, worst {a[:,1].max():.3f}')
    print(f'  8(ln K + 2) = {8*(math.log(K)+2):.1f}')
with threadpool_limits(1):
    cl_kmeanspp()
```

On 25 well-separated Gaussian clusters in the plane, measured against Lloyd's algorithm started at the true centres, k-means++ seeds cost on average 2.38 times the reference before any iteration and 1.237 times after Lloyd (worst of 40 runs 1.664), while uniform seeds cost 6.09 times before and 1.813 after (worst 3.009). The guarantee $8(\ln k+2)=41.8$ is far from the typical case, as worst-case bounds usually are.

### Spectral clustering: the relaxation and Cheeger's inequality

For a graph with weights $W_{ij}$, degrees $d_i$ and a vertex set $S$, the **conductance** is $\phi(S)=\mathrm{cut}(S,\bar S)/\min(\mathrm{vol}(S),\mathrm{vol}(\bar S))$, where $\mathrm{vol}(S)=\sum_{i\in S}d_i$; the graph's conductance $\phi_G$ is its minimum over $S$, a normalised version of the minimum cut that rewards balanced partitions. Minimising it is NP-hard. Spectral clustering relaxes it: for an indicator-like vector $f$, the ratio $f^\top Lf/f^\top Df$ (with $L=D-W$) equals the normalised cut when $f$ takes two suitably chosen values on $S$ and $\bar S$, and dropping the two-value constraint while keeping $f\perp D\mathbf 1$ turns the problem into the generalised eigenproblem $Lf=\lambda Df$, whose second-smallest eigenvalue $\lambda_2$ is the second eigenvalue of the normalised Laplacian $I-D^{-1/2}WD^{-1/2}$. **Cheeger's inequality** bounds how much the relaxation loses:

```math
\frac{\lambda_2}2\le\phi_G\le\sqrt{2\lambda_2}.
```

*Proof of the easy direction.* For the optimal set $S$, the vector $f=\mathbf 1_S/\mathrm{vol}(S)-\mathbf 1_{\bar S}/\mathrm{vol}(\bar S)$ is orthogonal to $D\mathbf 1$, and a direct computation gives $f^\top Lf/f^\top Df=\mathrm{cut}(S,\bar S)\big(1/\mathrm{vol}(S)+1/\mathrm{vol}(\bar S)\big)\le2\phi(S)$. Since $\lambda_2$ is the minimum of this ratio over all such $f$ (Courant–Fischer, Chapter 1), $\lambda_2\le2\phi_G$. $\square$ The hard direction is constructive: sorting the vertices by the eigenvector's entries and taking the best of the $n-1$ prefix sets ("sweep cut") yields a set with conductance at most $\sqrt{2\lambda_2}$ (Chung, *Spectral Graph Theory*). The inequality explains both the success and the failure modes of spectral clustering. A small $\lambda_2$ certifies that a sparse cut exists and the sweep finds one; the square root means the guarantee is weak when $\lambda_2$ is moderate; and the eigengap between $\lambda_k$ and $\lambda_{k+1}$ plays the role of the gap in the Davis–Kahan bound (Chapter 1), deciding whether the $k$-dimensional spectral embedding is stable. The same $\lambda_2$ is the spectral gap of the random walk on the graph, so a graph that is easy to cluster is one on which a random walk mixes slowly between the clusters (Chapter 3's MCMC section).

```python
# Cheeger's inequality on a two-cluster graph: conductance of the best sweep cut versus lambda_2.
def cl_cheeger(seed=1002, n=150):
    g = np.random.default_rng(seed)
    for bridge in (0.002, 0.02, 0.2):
        P = np.where(np.arange(2 * n)[:, None] // n == np.arange(2 * n)[None] // n, 0.2, bridge)
        A = (g.uniform(size=(2 * n, 2 * n)) < P).astype(float); A = np.triu(A, 1); A = A + A.T
        d = A.sum(1); Dm = 1 / np.sqrt(d)
        Lsym = np.eye(2 * n) - Dm[:, None] * A * Dm[None]
        w, V = np.linalg.eigh(Lsym); lam2 = w[1]; f = Dm * V[:, 1]
        order = np.argsort(f); best = 1.0; vol = d.sum()
        inS = np.zeros(2 * n, bool)
        for k in range(1, 2 * n):
            inS[order[k - 1]] = True
            cut = A[inS][:, ~inS].sum(); vS = d[inS].sum()
            best = min(best, cut / min(vS, vol - vS))
        labels = f > np.median(f); truth = np.arange(2 * n) >= n
        acc = max(np.mean(labels == truth), np.mean(labels != truth))
        print(f'bridge prob {bridge}: lambda_2 {lam2:.4f}; sweep conductance {best:.4f}; '
              f'Cheeger lambda_2/2 <= phi <= sqrt(2 lambda_2): {lam2/2:.4f} <= {best:.4f} <= {math.sqrt(2*lam2):.4f}; split accuracy {acc:.3f}')
with threadpool_limits(1):
    cl_cheeger()
```

For two 150-node random communities with within-community edge probability 0.2 and bridge probabilities 0.002, 0.02 and 0.2, the second eigenvalues of the normalised Laplacian are 0.0158, 0.1815 and 0.7777, and the sweep cuts have conductance 0.0085, 0.0988 and 0.4301, each between $\lambda_2/2$ and $\sqrt{2\lambda_2}$ and close to the lower end. The median split of the eigenvector recovers the two communities perfectly in the first two graphs and is at chance (accuracy 0.547) in the third, where no community structure remains.

### Random matrices: what pure noise looks like

Many questions in ML practice are questions about noise. Is the largest eigenvalue of this sample covariance a real direction of variation or a sampling artefact? Is the spectrum of a trained weight matrix different from that of its initialisation? How many principal components should be kept? Random-matrix theory gives the reference answers, and they are counter-intuitive because they hold in the regime that ML actually occupies, where the dimension $p$ is a fixed fraction of the sample size $n$ rather than negligible.

**The Marčenko–Pastur law.** Let $X\in\mathbb{R}^{n\times p}$ have independent entries with mean 0 and variance 1, so that the population covariance is the identity, and let $S=X^\top X/n$ be the sample covariance. As $n,p\to\infty$ with $p/n\to\gamma\in(0,1]$, the empirical distribution of the eigenvalues of $S$ converges almost surely to the density

```math
f_\gamma(\lambda)=\frac{\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)}}{2\pi\gamma\lambda},\qquad \lambda\in[\lambda_-,\lambda_+],\qquad \lambda_\pm=(1\pm\sqrt\gamma)^2
```

(Marčenko and Pastur 1967; for $\gamma>1$ there is in addition an atom of mass $1-1/\gamma$ at zero, because $S$ then has rank $n< p$). The full proof uses the Stieltjes transform and is not given here. Its first two moments can be derived directly, and they already carry the main message. The mean eigenvalue is $\tfrac1p\mathrm{tr}S=\tfrac1{np}\sum_{i,a}X_{ia}^2$, whose expectation is exactly 1. For the second moment,

```math
\frac1p\mathbb{E}\thinspace\mathrm{tr}(S^2)=\frac{1}{pn^2}\sum_{a,b=1}^p\mathbb{E}\Big(\sum_{i=1}^nX_{ia}X_{ib}\Big)^2.
```

For $a=b$ the inner expectation is $n\thinspace\mathbb{E}X^4+n(n-1)$, which is $n^2$ to leading order; these $p$ terms contribute $1$. For $a\neq b$ only the diagonal terms $i=i'$ survive the expectation, giving $n$; these $p(p-1)$ terms contribute $p(p-1)n/(pn^2)\to\gamma$. The second moment is therefore $1+\gamma$, and the variance of the eigenvalue distribution is $\gamma$. Although every population eigenvalue equals one, the sample eigenvalues spread over an interval of width $4\sqrt\gamma$. With $n=2000$ samples in $p=500$ dimensions ($\gamma=1/4$) they fill $[0.25,2.25]$: the largest sample variance overstates the true one by a factor of 2.25 and the smallest understates it by a factor of four, purely by chance. Rules such as "keep components whose eigenvalue exceeds one" are therefore meaningless at this aspect ratio, the sample covariance is not consistent in operator norm unless $p/n\to0$, and its inverse is badly biased. This is the motivation for shrinkage estimators of covariance (Ledoit and Wolf 2004), which pull the sample eigenvalues back toward their mean.

**The semicircle law.** For a symmetric $W\in\mathbb{R}^{N\times N}$ with independent entries above the diagonal of mean 0 and variance $1/N$, the eigenvalue distribution converges to $\rho(x)=\sqrt{4-x^2}/(2\pi)$ on $[-2,2]$ (Wigner). The moment proof counts terms: $\tfrac1N\mathbb{E}\thinspace\mathrm{tr}W^{2k}$ is a sum over closed walks of length $2k$ on the indices, and to leading order only walks that traverse each edge exactly twice in a non-crossing pattern survive; there are $C_k=\binom{2k}{k}/(k+1)$ of them, the Catalan numbers of Chapter 3, which are exactly the even moments of $\rho$. A random Gaussian weight matrix at initialisation, or the Hessian of a loss at a random point, is often compared with this law; departures from it, an isolated outlier or a heavy tail, are where structure lives.

**The spiked model and the BBP transition.** Now let the population covariance be $\Sigma=I+(\ell-1)vv^\top$ with a unit vector $v$ and $\ell>1$: one real direction of excess variance, the simplest model of signal plus noise. Draw $n$ samples and compute the top eigenpair $(\hat\lambda,\hat v)$ of $S$. With $p/n\to\gamma$ (Baik, Ben Arous and Péché 2005 for complex data; Baik and Silverstein 2006 and Paul 2007 for real data):

```math
\hat\lambda\to\begin{cases}(1+\sqrt\gamma)^2,&\ell\le1+\sqrt\gamma,\\[2pt] \ell\Big(1+\dfrac{\gamma}{\ell-1}\Big),&\ell>1+\sqrt\gamma,\end{cases}\qquad
\langle\hat v,v\rangle^2\to\begin{cases}0,&\ell\le1+\sqrt\gamma,\\[2pt] \dfrac{1-\gamma/(\ell-1)^2}{1+\gamma/(\ell-1)},&\ell>1+\sqrt\gamma.\end{cases}
```

The threshold $\ell_c=1+\sqrt\gamma$ is a genuine phase transition. Below it, the spike is invisible: the top sample eigenvalue sits at the noise edge and the top sample eigenvector is asymptotically orthogonal to the true direction, so no amount of cleverness applied to $\hat v$ recovers $v$. Above it, the eigenvalue separates from the bulk but is biased upward, and the eigenvector is only partially aligned. For $\gamma=1/4$ the threshold is $\ell_c=1.5$; a spike of $\ell=3$ produces a sample eigenvalue near $3(1+0.25/2)=3.375$ and a squared overlap of $(1-0.25/4)/(1+0.25/2)=0.833$. In words: a direction with three times the variance of the noise, estimated from four samples per dimension, is recovered at an angle of about $24^\circ$. This is the quantitative reason why principal components, embeddings' top directions and "effective rank" estimates computed from few samples per dimension must be interpreted against the noise edge, and it governs how the PCA section above should be read, and it reappears in Chapter 4 (high-dimensional logistic regression) and Chapter 12.

The finite-sample picture differs from the limits in a predictable way. The largest eigenvalue of a pure-noise sample covariance fluctuates on the scale $n^{-2/3}$ around $\lambda_+$, with the Tracy–Widom distribution (Johnstone 2001), so for $n$ in the thousands the observed edge sits slightly inside the limit; a supercritical spike's eigenvalue fluctuates on the larger scale $n^{-1/2}$.

**Research note.** Martin and Mahoney (2021, *JMLR*) observed that the empirical spectral densities of trained layers depart from Marčenko–Pastur with power-law tails and proposed the fitted tail exponent as a model-quality metric. The observation of heavy tails is reproducible; the interpretation as "self-regularisation" and the metric's predictive value are correlational and debated. A careful candidate states the null model (Marčenko–Pastur at the layer's aspect ratio, with the initialisation scale) before claiming that a spectrum shows learned structure.

```python
# Random-matrix laws: Marchenko-Pastur edges and moments, semicircle, BBP spike.
def la_random_matrices(seed=102):
    g = np.random.default_rng(seed)
    n, p = 2000, 500; gam = p / n
    X = g.standard_normal((n, p))
    ev = np.linalg.eigvalsh(X.T @ X / n)
    print(f'MP gamma={gam}: edges predicted {(1-gam**.5)**2:.4f}, {(1+gam**.5)**2:.4f};'
          f' observed {ev.min():.4f}, {ev.max():.4f}')
    print(f'MP moments: mean {ev.mean():.4f} (1), second {np.mean(ev**2):.4f} ({1+gam:.4f})')
    N = 1000
    G = g.standard_normal((N, N)); W = (G + G.T) / np.sqrt(2 * N)
    w = np.linalg.eigvalsh(W)
    pred = (math.sqrt(3) / 2 + math.pi / 3) / math.pi   # semicircle mass on [-1, 1]
    print(f'semicircle: range {w.min():.3f}..{w.max():.3f}; mass in [-1,1] {np.mean(abs(w) <= 1):.4f} vs {pred:.4f}')
    for ell in (1.25, 3.0):
        tops, ovs = [], []
        for r in range(20):
            Z = g.standard_normal((n, p)); Z[:, 0] *= math.sqrt(ell)   # spike along e_1
            vals, vecs = np.linalg.eigh(Z.T @ Z / n)
            tops.append(vals[-1]); ovs.append(vecs[0, -1] ** 2)
        if ell > 1 + gam ** .5:
            pt = ell * (1 + gam / (ell - 1)); po = (1 - gam / (ell - 1) ** 2) / (1 + gam / (ell - 1))
        else:
            pt = (1 + gam ** .5) ** 2; po = 0.0
        print(f'spike ell={ell}: top eig {np.mean(tops):.4f} (pred {pt:.4f}), '
              f'overlap^2 {np.mean(ovs):.4f} (pred {po:.4f}); sd of top eig {np.std(tops):.4f}')
la_random_matrices()
```

At $n=2000$, $p=500$ the observed noise edges are 0.2573 and 2.2184 against the limits 0.25 and 2.25, inside them as the Tracy–Widom scale predicts, and the first two spectral moments are 1.0017 and 1.2521 against 1 and 1.25. The $1000\times1000$ Wigner matrix has its spectrum in $[-1.979,1.992]$ and puts a fraction 0.6090 of its eigenvalues in $[-1,1]$, equal to the semicircle's $(\sqrt3/2+\pi/3)/\pi=0.6090$ to four digits. Averaged over 20 draws, a subcritical spike $\ell=1.25$ leaves the top eigenvalue at 2.2303, at the noise edge, with squared overlap 0.0045; the supercritical spike $\ell=3$ gives 3.3715 against the predicted 3.375 (standard deviation over draws 0.0823) and squared overlap 0.8321 against 0.8333.

### Randomised numerical linear algebra

Random projections compress a matrix while provably preserving the geometry needed for a task. The three results below are the ones an expert should be able to prove or state precisely.

**The Johnson–Lindenstrauss lemma.** For $n$ points in $\mathbb{R}^d$, $0< \epsilon<1$ and

```math
k\ge\frac{4\ln n}{\epsilon^2/2-\epsilon^3/3},
```

there is a linear map $f:\mathbb{R}^d\to\mathbb{R}^k$ with $(1-\epsilon)\Vert u-v\Vert^2\le\Vert f(u)-f(v)\Vert^2\le(1+\epsilon)\Vert u-v\Vert^2$ for every pair of the points, and a Gaussian matrix with entries of variance $1/k$ is such a map with probability at least $1/n$.

*Proof (after Dasgupta and Gupta 2003).* Fix a difference vector and scale it to unit length, $x$. With $f(x)=S^\top x$ and $S\in\mathbb{R}^{d\times k}$ having independent $\mathcal N(0,1/k)$ entries, each coordinate of $\sqrt kS^\top x$ is standard normal and the coordinates are independent, so $Q=k\Vert f(x)\Vert^2$ is $\chi^2_k$, with moment-generating function $(1-2t)^{-k/2}$ for $t<1/2$. The Chernoff method of Chapter 3 gives, for the upper tail,

```math
P\big(Q\ge(1+\epsilon)k\big)\le\min_{0< t<1/2}e^{-t(1+\epsilon)k}(1-2t)^{-k/2}=\big((1+\epsilon)e^{-\epsilon}\big)^{k/2}\le\exp\Big(-\frac k2\Big(\frac{\epsilon^2}{2}-\frac{\epsilon^3}{3}\Big)\Big),
```

where the minimiser is $t=\epsilon/(2(1+\epsilon))$ and the last step uses $\ln(1+\epsilon)\le\epsilon-\epsilon^2/2+\epsilon^3/3$. The lower tail is bounded the same way by $((1-\epsilon)e^{\epsilon})^{k/2}\le e^{-k\epsilon^2/4}$, which is smaller. A union bound over the $n(n-1)/2$ pairs puts the failure probability below $n(n-1)\exp(-\tfrac k2(\epsilon^2/2-\epsilon^3/3))$, which is at most $(n-1)/n$ when $k$ satisfies the stated bound. $\square$

The target dimension does not depend on $d$ at all, only logarithmically on the number of points, and the $\epsilon^{-2}\log n$ dependence is optimal for linear and nonlinear maps alike (Larsen and Nelson 2017). The constant in the proof is pessimistic because the union bound treats all pairs as if their failures were disjoint.

**The randomised range finder and its guarantee.** The randomised SVD of Chapter 1 forms $Y=A\Omega$ with a Gaussian $\Omega\in\mathbb{R}^{n\times(r+q)}$ ($r$ the target rank, $q$ the oversampling), orthonormalises $Y=QR$ and works with $Q^\top A$. Halko, Martinsson and Tropp (2011, Theorem 10.5) prove that for $q\ge2$

```math
\mathbb{E}\Vert A-QQ^\top A\Vert_F\le\Big(1+\frac{r}{q-1}\Big)^{1/2}\Big(\sum_{j>r}\sigma_j^2\Big)^{1/2}.
```

The right-hand factor is the Eckart–Young optimum, so a handful of oversampled columns comes within a constant factor of the best rank-$`r`$ approximation in expectation, with exponentially small probability of doing much worse. The factor $r/(q-1)$ explains why oversampling by 5 to 10 columns is standard: with $q=1$ the bound is infinite, because a Gaussian matrix with exactly $r$ columns can be nearly singular on the dominant subspace. When the tail $\sum_{j>r}\sigma_j^2$ is large because the spectrum decays slowly, the power iterations $(AA^\top)^tA\Omega$ replace $\sigma_j$ by $\sigma_j^{2t+1}$ in the analysis and sharpen the separation.

**Sketching least squares.** The same idea accelerates regression. If $S\in\mathbb{R}^{m\times n}$ is a random matrix and $U\in\mathbb{R}^{n\times d}$ has orthonormal columns, then $SU$ is an $m\times d$ Gaussian matrix (for Gaussian $S$ with entries of variance $1/m$), whose singular values lie, by the Marčenko–Pastur edges just derived, in $[1-\sqrt{d/m},1+\sqrt{d/m}]$ asymptotically. Hence $S$ nearly preserves the norm of every vector in the column space of a design matrix $A=UR_A$. Two uses follow. Sketch-and-solve replaces $\min\Vert Ax-b\Vert$ by $\min\Vert S(Ax-b)\Vert$ and obtains a residual within a factor $1+\epsilon$ of optimal when $m$ is of order $d/\epsilon^2$; sketch-and-precondition computes $SA=QR$ and uses $R$ as a preconditioner, because $AR^{-1}$ then has condition number at most $(1+\sqrt{d/m})/(1-\sqrt{d/m})$, which is 3 for $m=4d$, regardless of how ill-conditioned $A$ is (the idea behind Blendenpik and LSRN). An iterative solver such as LSQR then converges in a number of iterations independent of $\kappa(A)$.

**Trace estimation with matrix–vector products.** Curvature diagnostics need $\mathrm{tr}(H)$ or $\mathrm{tr}f(H)$ for a Hessian available only through Hessian–vector products (Chapter 2). For any random $z$ with $\mathbb{E}zz^\top=I$, $\mathbb{E}[z^\top Az]=\mathrm{tr}(A\thinspace\mathbb{E}zz^\top)=\mathrm{tr}A$ (Hutchinson 1989). The variance depends on the probe. For symmetric $A$,

```math
\mathrm{Var}(z^\top Az)=\sum_{ijkl}A_{ij}A_{kl}\big(\mathbb{E}[z_iz_jz_kz_l]-\delta_{ij}\delta_{kl}\big).
```

For Gaussian $z$ the fourth moment is $\delta_{ij}\delta_{kl}+\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk}$ (Isserlis), so the variance is $2\Vert A\Vert_F^2$. For Rademacher $z$ ($\pm1$ with equal probability) the same three pairings occur except that $\mathbb{E}z_i^4=1$ instead of 3, which removes $2\sum_iA_{ii}^2$: the variance is $2(\Vert A\Vert_F^2-\sum_iA_{ii}^2)$, never larger and zero for a diagonal matrix. With $s$ probes the standard error falls as $1/\sqrt s$, so relative accuracy $\epsilon$ costs $O(\epsilon^{-2})$ products; Hutch++ (Meyer, Musco, Musco and Woodruff 2021) first captures the top of the spectrum with a randomised range finder and applies Hutchinson only to the remainder, reducing the cost to $O(\epsilon^{-1})$ products for positive semidefinite matrices. Stochastic Lanczos quadrature combines Hutchinson probes with the Lanczos tridiagonalisation of Chapter 1 to estimate the whole spectral density $\tfrac1n\sum_i\delta(\lambda-\lambda_i)$, which is how Hessian spectra of networks with millions of parameters are measured (Ghorbani, Krishnan and Xiao 2019).

```python
# Johnson-Lindenstrauss, range-finder bound, sketch preconditioning, Hutchinson variance.
def la_randnla(seed=103):
    g = np.random.default_rng(seed)
    npts, d, eps = 200, 10000, 0.25
    k = math.ceil(4 * math.log(npts) / (eps**2 / 2 - eps**3 / 3))
    P = g.standard_normal((npts, d))
    Y = P @ (g.standard_normal((d, k)) / math.sqrt(k))
    i, j = np.triu_indices(npts, 1)
    def sqdist(Z):
        G = Z @ Z.T; dg = np.diag(G); return dg[i] + dg[j] - 2 * G[i, j]
    ratio = sqdist(Y) / sqdist(P)
    print(f'JL: k={k} for n={npts}, eps={eps}; squared-distance ratios {ratio.min():.4f}..{ratio.max():.4f}')
    m, n, r, q = 400, 300, 10, 5
    U, _ = np.linalg.qr(g.standard_normal((m, n))); V, _ = np.linalg.qr(g.standard_normal((n, n)))
    sig = 1.0 / np.arange(1, n + 1)
    A = (U * sig) @ V.T
    errs = []
    for t in range(50):
        Q, _ = np.linalg.qr(A @ g.standard_normal((n, r + q)))
        errs.append(np.linalg.norm(A - Q @ (Q.T @ A)))
    tail = math.sqrt((sig[r:] ** 2).sum())
    print(f'range finder: optimal {tail:.4f}, mean error {np.mean(errs):.4f}, max {np.max(errs):.4f}, '
          f'bound on the expected error {math.sqrt(1 + r / (q - 1)) * tail:.4f}')
    nn, dd, mm = 4000, 50, 200
    Aill = g.standard_normal((nn, dd)) @ np.diag(np.logspace(0, -8, dd))
    _, Rs = np.linalg.qr((g.standard_normal((mm, nn)) / math.sqrt(mm)) @ Aill)
    print(f'sketch preconditioning: cond(A) {np.linalg.cond(Aill):.2e}, cond(A R^-1) '
          f'{np.linalg.cond(Aill @ np.linalg.inv(Rs)):.3f}, edge prediction {(1+math.sqrt(dd/mm))/(1-math.sqrt(dd/mm)):.3f}')
    B = g.standard_normal((50, 50)); M = B @ B.T / 50 + np.diag(np.linspace(0, 5, 50))
    fro2 = (M**2).sum(); dg2 = (np.diag(M)**2).sum()
    Zg = g.standard_normal((20000, 50)); Zr = g.choice([-1.0, 1.0], size=(20000, 50))
    eg = np.einsum('ij,jk,ik->i', Zg, M, Zg); er = np.einsum('ij,jk,ik->i', Zr, M, Zr)
    print(f'Hutchinson: trace {np.trace(M):.3f}; Gaussian mean {eg.mean():.3f} var {eg.var():.1f} (pred {2*fro2:.1f}); '
          f'Rademacher mean {er.mean():.3f} var {er.var():.1f} (pred {2*(fro2-dg2):.1f})')
la_randnla()
```

For 200 points in 10,000 dimensions and $\epsilon=0.25$, the bound asks for $k=814$, and all 19,900 squared distances are preserved within the ratios 0.8271 to 1.2435, inside $[0.75,1.25]$. On a $400\times300$ matrix with $\sigma_j=1/j$, rank $r=10$ and oversampling $q=5$, the optimal error is 0.3030, the randomised error averages 0.3907 over 50 draws with a maximum of 0.4412, and the bound on its expectation is 0.5670. A Gaussian sketch with $m=4d$ rows turns a design with condition number $1.03\times10^{8}$ into $AR^{-1}$ with condition number 2.752, under the edge prediction of 3. Over 20,000 single-probe Hutchinson estimates of a trace of 174.207, Gaussian probes have variance 1552.0 against the predicted 1541.2 and Rademacher probes 100.4 against 99.6: for this matrix, whose diagonal carries most of its Frobenius mass, Rademacher probes need about fifteen times fewer samples for the same accuracy.

### Why t-SNE has a heavy-tailed kernel

Let $p_{ij}$ be the fixed, symmetric input affinity of the ordered pair $(i,j)$, with $\sum_{i\ne j}p_{ij}=1$. Let $y_i$ be point $i$'s position in the plot. Define $w_{ij}=1/(1+\lVert y_i-y_j\rVert^2)$ and $Z=\sum_{k\ne l}w_{kl}$. The plot affinities are $q_{ij}=w_{ij}/Z$. The loss is the KL divergence $\sum_{i\ne j}p_{ij}\log(p_{ij}/q_{ij})$. When moving a point, $p_{ij}$ stays fixed. Replace $\log q_{ij}$ by $\log w_{ij}-\log Z$. Up to a constant, the loss becomes $-\sum_{i\ne j}p_{ij}\log w_{ij}+\log Z$.

Only pairs containing $i$ change when $y_i$ moves. For one of those, the derivative of the squared distance with respect to $y_i$ is $2(y_i-y_j)$. So the gradient of $w_{ij}$ is $-2w_{ij}^2(y_i-y_j)$ and that of $\log w_{ij}$ is $-2w_{ij}(y_i-y_j)$. Each pair appears twice in the ordered sum, as $(i,j)$ and $(j,i)$. The first term contributes $4\sum_{j\ne i} p_{ij}w_{ij}(y_i-y_j)$. The $\log Z$ term contributes $-4\sum_{j\ne i}(w_{ij}/Z)w_{ij}(y_i-y_j)$. Replacing $w_{ij}/Z$ by $q_{ij}$ and combining gives

```math
\frac{\partial\mathrm{KL}}{\partial y_i}=4\sum_{j\ne i}(p_{ij}-q_{ij})w_{ij}(y_i-y_j).
```

Each pair acts as a spring: attractive when the embedding underrepresents the pair's input affinity ($p_{ij}>q_{ij}$), repulsive otherwise, with a stiffness $w_{ij}$ that decays like the inverse squared distance. The Student-$`t`$ kernel addresses the **crowding problem** (van der Maaten and Hinton 2008). In $d$ dimensions the volume of a ball grows like $r^d$, so a point can have many equidistant moderate-distance neighbours, but in two dimensions there is room for far fewer. With a Gaussian kernel in the embedding, moderate input distances must be mapped to moderate embedding distances, and the points crush together. A heavy-tailed kernel lets moderately distant pairs be placed far apart at little cost, which opens gaps between clusters. The same analysis gives the method's well-known failure modes: distances between clusters and cluster sizes in a t-SNE plot are not meaningful, because the objective barely penalises them, and the perplexity parameter sets the neighbourhood size whose structure is preserved. Theoretical results now explain when t-SNE's early-exaggeration phase recovers well-separated clusters (Linderman and Steinerberger 2019; Arora, Hu and Kothari 2018), but no guarantee covers global geometry.

```python
# The t-SNE gradient, derived in the text, against finite differences.
def cl_tsne_kl(Y, P):
    D = ((Y[:, None] - Y[None]) ** 2).sum(-1); Wt = 1 / (1 + D); np.fill_diagonal(Wt, 0); Q = Wt / Wt.sum()
    m = P > 0
    return np.sum(P[m] * np.log(P[m] / Q[m])), Q, Wt
def cl_tsne_grad(seed=1003, n=30):
    g = np.random.default_rng(seed)
    P = g.uniform(size=(n, n)); P = P + P.T; np.fill_diagonal(P, 0); P /= P.sum()
    Y = g.standard_normal((n, 2))
    _, Q, Wt = cl_tsne_kl(Y, P)
    G = 4 * (((P - Q) * Wt)[:, :, None] * (Y[:, None] - Y[None])).sum(1)
    h = 1e-6; i, j = 7, 1; E = np.zeros_like(Y); E[i, j] = h
    fd = (cl_tsne_kl(Y + E, P)[0] - cl_tsne_kl(Y - E, P)[0]) / (2 * h)
    print(f't-SNE gradient: analytic {G[i, j]:.8f}, finite difference {fd:.8f}')
cl_tsne_grad()
```

At a random configuration of 30 points, the analytic gradient component, $-0.00155944$, equals a central finite difference of the KL objective to all printed digits.

### Why ICA is identifiable and PCA is not

PCA and whitening determine a linear transformation only up to rotation: if $z$ is white, so is $Rz$ for every orthogonal $R$ (Chapter 1). ICA removes the rotation by assuming the sources are independent and non-Gaussian. **Theorem (Comon 1994, from the Darmois–Skitovich theorem).** If $x=As$ with $A$ invertible and the components of $s$ independent with at most one Gaussian component, then any $W$ making the components of $Wx$ independent satisfies $WA=P\Lambda$, a permutation times a diagonal scaling. With two or more Gaussian sources the theorem fails, because a rotation of independent Gaussians with equal variance is again a set of independent Gaussians; no statistic of any order can distinguish the rotated from the original sources. The identifiability argument also explains the algorithm. After whitening, unmixing is a rotation, and by the central limit theorem (Chapter 3) mixtures of independent variables are closer to Gaussian than the sources, so the sources are the directions that maximise non-Gaussianity. FastICA (Hyvärinen and Oja 2000) maximises a contrast such as $\mathbb E[G(w^\top x)]$ with $G(u)=\log\cosh u$ by the fixed-point iteration

```math
w\leftarrow\mathbb E\big[x\thinspace g(w^\top x)\big]-\mathbb E\big[g'(w^\top x)\big]w,\qquad w\leftarrow w/\Vert w\Vert,
```

with $g=G'$, which is a Newton step on the constrained objective and converges cubically for the kurtosis contrast. The same identifiability question is central to nonlinear ICA and to disentangled representation learning, where it is known that without additional structure (auxiliary variables, temporal dependence) nonlinear ICA is not identifiable (Hyvärinen and Pajunen 1999; Khemakhem et al. 2020).

```python
# ICA: non-Gaussian sources are identifiable; Gaussian ones are not.
from sklearn.decomposition import FastICA
def cl_amari(W, A):
    P = np.abs(W @ A); k = len(P)
    return ((P / P.max(1, keepdims=True)).sum() - k + (P / P.max(0, keepdims=True)).sum() - k) / (2 * k * (k - 1))
def cl_ica(seed=1004, n=20000):
    g = np.random.default_rng(seed)
    A = np.array([[1.0, 0.6], [0.4, 1.0]])
    for name, S in (('uniform + Laplace', np.column_stack([g.uniform(-1.7, 1.7, n), g.laplace(0, 0.7, n)])),
                    ('two Gaussians', g.standard_normal((n, 2)))):
        ica = FastICA(n_components=2, whiten='unit-variance', random_state=0, max_iter=1000).fit(S @ A.T)
        print(f'FastICA on {name:17s}: Amari error of the unmixing {cl_amari(ica.components_, A):.4f} (0 is perfect)')
with threadpool_limits(1):
    cl_ica()
```

Mixing a uniform and a Laplace source with a fixed matrix, FastICA recovers the unmixing up to permutation and scale with an Amari error of 0.0090; mixing two Gaussian sources the same way, it returns an essentially arbitrary rotation with Amari error 0.6379.

### Tensor decompositions

A tensor with three or more axes has no SVD with all of the matrix case's properties, and the differences are what an expert is asked about. The **CP decomposition** writes $\mathcal T=\sum_{r=1}^Ra_r\otimes b_r\otimes c_r$, and the smallest such $R$ is the tensor rank. Unlike a matrix factorisation, which is unique only up to an invertible change of basis between the factors, CP is often essentially unique: Kruskal's theorem (1977) guarantees uniqueness up to permutation and scaling when $k_A+k_B+k_C\ge2R+2$, where $k_A$ is the largest $k$ such that every $k$ columns of the factor matrix $A$ are independent. This uniqueness is what makes tensor methods identify latent-variable models from third-order moments (Anandkumar et al. 2014), the moment-based alternative to the EM algorithm above. The price is that computing tensor rank is NP-hard (Håstad 1990; Hillar and Lim 2013) and that a best rank-$`R`$ approximation may not exist: the set of tensors of rank at most $R$ is not closed. The standard example is

```math
\mathcal T=a\otimes a\otimes b+a\otimes b\otimes a+b\otimes a\otimes a=\lim_{\epsilon\to0}\frac1\epsilon\Big[(a+\epsilon b)^{\otimes3}-a^{\otimes3}\Big],
```

which for independent $a,b$ has rank 3 but is a limit of rank-2 tensors whose factors grow like $1/\epsilon$ (de Silva and Lim 2008). An alternating-least-squares CP fit to such a tensor shows "degenerate" components whose norms diverge while their sum converges; this is the tensor-specific failure mode to recognise.

The **Tucker decomposition** writes $\mathcal T=\mathcal G\times_1U_1\times_2U_2\times_3U_3$ with a small core $\mathcal G$ and factor matrices with orthonormal columns. The higher-order SVD takes each $U_k$ from the left singular vectors of the mode-$`k`$ unfolding (the matrix whose columns are the mode-$`k`$ fibres) and is quasi-optimal: its error is within a factor $\sqrt N$ of the best multilinear rank approximation for an $N$-way tensor (De Lathauwer, De Moor and Vandewalle 2000). Tucker and the tensor-train format are used to compress convolution kernels and embedding tables (Chapter 45); the guarantee is on the tensor's reconstruction error, and, as with Eckart–Young for matrices, not on the network's output error on real activations.

```python
# Border rank: rank-2 tensors converge to a rank-3 tensor while their factors diverge.
def la_border_rank(seed=106):
    g = np.random.default_rng(seed)
    u, v = g.standard_normal(4), g.standard_normal(4)
    o3 = lambda x, y, z: np.einsum('i,j,k->ijk', x, y, z)
    T = o3(u, u, v) + o3(u, v, u) + o3(v, u, u)
    for e in (1e-1, 1e-2, 1e-3):
        w = u + e * v; Te = (o3(w, w, w) - o3(u, u, u)) / e
        print(f'eps={e:g}: relative error {np.linalg.norm(Te - T) / np.linalg.norm(T):.2e}, '
              f'norm of the first rank-one term {np.linalg.norm(w)**3 / e:.1f}')
la_border_rank()
```

The relative error of the rank-2 approximation falls in proportion to $\epsilon$ (0.212, 0.0201 and 0.00200 for this seed) while the norm of each rank-one term grows like $1/\epsilon$ (16.4, 127.3 and 1244.1): the infimum of the approximation error over rank-2 tensors is zero, but no rank-2 tensor attains it.

**Exercise 10.RMT1.** A team computes the top eigenvalue of the sample covariance of 768-dimensional embeddings from 3,072 examples and finds 2.1 times the average eigenvalue. Is that evidence of a dominant direction? **Solution.** Not by itself. With $\gamma=768/3072=1/4$ and isotropic noise, the Marčenko–Pastur upper edge is $(1+\sqrt{1/4})^2=2.25$ times the mean, so 2.1 is inside the noise bulk. A real spike must exceed the edge, which corresponds to a population eigenvalue above $1+\sqrt\gamma=1.5$ times the noise level, and even then its eigenvector is only partially aligned with the truth. The comparison should be made after standardising each coordinate and, better, against a shuffled-column null computed on the same data.

**Exercise 10.RNLA1.** Why does Hutchinson's estimator with Rademacher probes have zero variance on a diagonal matrix, and what does this suggest for a matrix whose largest entries lie on the diagonal? **Solution.** For diagonal $A$, $z^\top Az=\sum_iA_{ii}z_i^2=\sum_iA_{ii}$ exactly because $z_i^2=1$. In general the variance is $2\sum_{i\ne j}A_{ij}^2$, so the estimator is efficient when off-diagonal mass is small; for a matrix dominated by a few large eigenvalues instead, deflating the top eigenspace first (Hutch++) removes most of the variance.

**Exercise 10.T1.** A team whitens a 64-channel EEG recording and reports the whitened channels as "independent brain sources". What is wrong, and what would identify sources? **Solution.** Whitening fixes the sources only up to an arbitrary rotation, so the reported channels are one of infinitely many uncorrelated mixtures. Independence beyond second order must be used: ICA identifies sources up to permutation and scale, provided at most one source is Gaussian and the linear, instantaneous mixing model holds.

**Exercise 10.T2.** Spectral clustering of a similarity graph gives $\lambda_2=0.3$ for the normalised Laplacian. What does Cheeger's inequality say about whether a good two-way partition exists? **Solution.** The graph's conductance lies between $0.15$ and $\sqrt{0.6}\approx0.77$. The lower bound says every partition cuts at least 15 percent of the smaller side's edge volume, so there is no sparse cut; well-separated clusters would show a much smaller $\lambda_2$. The square-root upper bound is too weak to promise a good cut from the sweep.

### Keep mixture covariances away from zero

The laboratory constrains every covariance eigenvalue to be at least a fixed positive floor. An eigenvalue gives the variance along its eigenvector. The constraint prevents the fit from putting variance zero along a direction while claiming an ordinary Gaussian density.

For a component, let $c_j$ be the eigenvalues of its weighted sample covariance. The constrained solution keeps the sample covariance's eigenvectors. To see the minimization, work with the precision matrix $P$, the inverse of the fitted covariance. In the sample eigenbasis, the trace term of the objective above depends only on the diagonal entries of $P$. The determinant of a positive definite matrix is at most the product of its diagonal entries. Removing off-diagonal entries therefore keeps the trace term and improves or preserves minus the log-determinant. The diagonal entries still satisfy the precision upper bound, since $P\preceq I/f$ under a covariance floor $f$. Restating the objective one direction at a time gives $\log v_j+c_j/v_j$, where $v_j\ge f$ is the fitted variance. Its derivative is $(v_j-c_j)/v_j^2$. The minimum is at $c_j$ if that point is feasible, and at $f$ if $c_j< f$. For example, with sample variances 0 and 4 and a floor of 0.1, the fitted variances are 0.1 and 4.

This is an exact covariance update for the *constrained* objective. Adding a fixed constant to all eigenvalues is a different update, even for an eigenvalue far above the floor. If a component has negligible total responsibility, the lab reports an error instead of dividing by a tiny number and asserting that the result is reliable. Dropping or restarting that component changes the run and needs its own evaluation rule.

## Implementation laboratory

```python
import numpy as np
rng = np.random.default_rng(0)

def kmeans(X, K, iters=100, init="++"):
    """Fit centers and return nearest-center labels for the returned centers."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.all(np.isfinite(X)):
        raise ValueError("X must be a finite matrix of point coordinates")
    N = len(X)
    if not 1 <= K <= N or iters < 1:
        raise ValueError("require 1 <= K <= N and iters >= 1")

    def distances(centers):
        return ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)

    if init == "++":
        chosen = np.zeros(N, dtype=bool)
        indices = [rng.integers(N)]
        chosen[indices[0]] = True
        for _ in range(K - 1):
            d2 = distances(X[indices]).min(axis=1)
            total = d2.sum()
            if total == 0:
                # The selected centers already cover all distinct locations.
                next_index = rng.choice(np.flatnonzero(~chosen))
            else:
                next_index = rng.choice(N, p=d2 / total)
            indices.append(next_index)
            chosen[next_index] = True
        C = X[indices]
    elif init == "random":
        C = X[rng.choice(N, K, replace=False)]
    else:
        raise ValueError("init must be '++' or 'random'")

    def assign(centers, previous):
        d2 = distances(centers)
        labels = d2.argmin(axis=1)
        if previous is not None:
            rows = np.arange(N)
            tied = d2[rows, previous] == d2[rows, labels]
            labels[tied] = previous[tied]
        return labels

    previous = None
    for _ in range(iters):
        labels = assign(C, previous)
        if previous is not None and np.array_equal(labels, previous):
            break
        C = np.array([
            X[labels == k].mean(axis=0) if np.any(labels == k) else C[k]
            for k in range(K)
        ])
        previous = labels
    labels = assign(C, previous)
    return labels, C, ((X - C[labels]) ** 2).sum()

original_centroid_fixture = np.array([[1.], [2.], [3.], [10.], [11.], [12.]])
source_labels, source_centers, source_error = kmeans(original_centroid_fixture, 2)
assert np.allclose(np.sort(source_centers.ravel()), [2.0, 11.0])
assert np.isclose(source_error, 4.0)
rng = np.random.default_rng(0)  # Keep later demonstrations on the same random stream.

duplicate_points = np.ones((4, 2))
labels, centers, objective = kmeans(duplicate_points, 3)
assert centers.shape == (3, 2) and objective == 0
np.testing.assert_array_equal(labels, np.zeros(4, dtype=int))
short_run = np.array([[0.], [1.], [8.], [11.]])
labels, centers, objective = kmeans(short_run, 2, iters=1)
d2 = (short_run - centers.T) ** 2
np.testing.assert_allclose(d2[np.arange(len(short_run)), labels], d2.min(axis=1))

# The one-dimensional local minimum from the text.
X1 = np.array([[0.0], [2.0], [10.0], [12.0], [20.0], [22.0]])
C = np.array([[0.0], [2.0], [10.0]])
for _ in range(10):
    z = np.abs(X1 - C.T).argmin(1); C = np.array([X1[z == k].mean(0) for k in range(3)])
print("stuck objective:", ((X1 - C[z]) ** 2).sum(), "centroids:", C.ravel())   # 104 at (0, 2, 16); optimum is 6

# EM for a two-dimensional GMM with a fixed lower bound on covariance eigenvalues.
def log_gauss(X, mu, S):
    d = X.shape[1]; L = np.linalg.cholesky(S)
    sol = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (sol ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)

def floor_covariance(covariance, floor):
    values, axes = np.linalg.eigh(covariance)
    return (axes * np.maximum(values, floor)) @ axes.T

assert np.allclose(floor_covariance(np.diag([0., 4.]), 0.1), np.diag([0.1, 4.]))

means = np.array([[0, 0], [4, 4], [0, 5]])
X = np.vstack([rng.multivariate_normal(m, np.eye(2) * s, 200) for m, s in zip(means, [0.5, 1.0, 0.3])])
K, (N, d) = 3, X.shape
pi = np.full(K, 1 / K); mu = kmeans(X, K)[1]; Sig = np.array([np.eye(d)] * K)   # k-means++ start
prev = -np.inf
for it in range(500):
    logp = np.stack([np.log(pi[k]) + log_gauss(X, mu[k], Sig[k]) for k in range(K)], 1)
    m = logp.max(1, keepdims=True)
    ll = (m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum()   # log-sum-exp for stability
    assert ll >= prev - 1e-8, "EM decreased the likelihood"
    if ll - prev < 1e-6: break
    prev = ll
    r = np.exp(logp - m); r /= r.sum(1, keepdims=True)        # E-step: responsibilities
    Nk = r.sum(0)                                             # M-step
    if np.any(Nk <= 1e-12):
        raise FloatingPointError("a component has negligible effective membership")
    pi = Nk / N
    mu = (r.T @ X) / Nk[:, None]
    updated_covariances = []
    for k in range(K):
        centered = X - mu[k]
        weighted_covariance = (centered.T @ (r[:, k, None] * centered)) / Nk[k]
        updated_covariances.append(floor_covariance(weighted_covariance, 1e-6))
    Sig = np.array(updated_covariances)
print("EM iterations:", it, " log-likelihood:", round(ll, 2), " means:\n", np.round(mu[np.argsort(mu[:, 0] + mu[:, 1])], 2))

# PCA by SVD; reconstruction error equals the sum of discarded eigenvalues.
A = rng.standard_normal((500, 3)) @ rng.standard_normal((3, 10)) + 0.1 * rng.standard_normal((500, 10))
Ac = A - A.mean(0)
U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
eig = s ** 2 / len(Ac); k = 3
recon = Ac @ Vt[:k].T @ Vt[:k]
print("explained:", np.round(eig[:4] / eig.sum(), 4),
      " recon error per point:", round(((Ac - recon) ** 2).sum() / len(Ac), 5), "= tail eigenvalues:", round(eig[k:].sum(), 5))

# Spectral clustering separates concentric rings that k-means cannot.
t = rng.uniform(0, 2 * np.pi, 400); rad = np.r_[np.ones(200), 3 * np.ones(200)]
R = np.column_stack([rad * np.cos(t), rad * np.sin(t)]) + 0.1 * rng.standard_normal((400, 2))
truth = np.r_[np.zeros(200), np.ones(200)]
D2 = ((R[:, None] - R[None]) ** 2).sum(-1)
W = np.exp(-D2 / (2 * 0.3 ** 2)); np.fill_diagonal(W, 0)
deg = W.sum(1); Lsym = np.eye(400) - W / np.sqrt(deg[:, None] * deg[None])
vals, vecs = np.linalg.eigh(Lsym)
emb = vecs[:, :2] / np.linalg.norm(vecs[:, :2], axis=1, keepdims=True)
zs = kmeans(emb, 2)[0]; zk = kmeans(R, 2)[0]
agree = lambda a, b: max((a == b).mean(), (a != b).mean())
print("spectral accuracy:", agree(zs, truth), " k-means accuracy:", agree(zk, truth))

# Johnson-Lindenstrauss: distortion of pairwise distances after random projection.
P = rng.standard_normal((100, 10_000)); k = 500
Rm = rng.standard_normal((k, 10_000)) / np.sqrt(k)
Q = P @ Rm.T
i, j = np.triu_indices(100, 1)
ratio = np.linalg.norm(Q[i] - Q[j], axis=1) / np.linalg.norm(P[i] - P[j], axis=1)
print("JL distance ratios: min", round(ratio.min(), 3), "max", round(ratio.max(), 3))
```

## Practice comparing two PCA implementations

The archived examples compute the same directions in two ways. Both start by subtracting the mean of the training rows. Both can tell you what fraction of the full training variance each retained direction explains. If the total variance is 10 and the largest eigenvalue is 7, a one-component fit explains $7/10=70$ percent. Normalizing only the retained eigenvalues would report 100 percent for every one-component fit with nonzero variance. With constant training data the total variance is zero, so this lab returns zero ratios by convention.

A fit returns its training mean, the retained directions and the variance in each. For new input, subtract the **stored training mean** before multiplying by the directions. For reconstruction, multiply the coordinates by the transpose of the directions and add the same mean. When two implementations return opposite vectors, their coordinates have opposite signs but their reconstructions still agree. If eigenvalues tie, compare the projection matrices for a complete tied subspace. If the requested dimension cuts through a tie, several subspaces can be equally good. Compare the reconstruction errors in that case.

```python
import numpy as np

def pca_small(X, k, method):
    n, d = X.shape
    if n < 2 or not 1 <= k <= min(n, d):
        raise ValueError("use at least two rows and a feasible positive rank")
    mean = X.mean(axis=0)
    centered = X - mean
    if method == "svd":
        _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
        axes = vectors[:k].T
        variances = singular[:k] ** 2 / (n - 1)
    elif method == "covariance":
        values, vectors = np.linalg.eigh(centered.T @ centered / (n - 1))
        order = np.argsort(values)[::-1][:k]
        axes = vectors[:, order]
        variances = np.maximum(values[order], 0)
    else:
        raise ValueError("unknown PCA method")
    total_variance = np.sum(centered ** 2) / (n - 1)
    ratios = variances / total_variance if total_variance > 0 else np.zeros(k)
    return mean, axes, variances, ratios


def pca_coordinates(rows, mean, axes):
    return (rows - mean) @ axes


def pca_reconstruction(coordinates, mean, axes):
    return coordinates @ axes.T + mean


for sample, dimensions in (
    (np.array([[0., 0.], [1., 2.], [2., 4.]]), 1),
    (np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]), 2),
    (np.ones((3, 2)), 2),
):
    mean_a, axes_a, var_a, ratios_a = pca_small(sample, dimensions, "covariance")
    mean_b, axes_b, var_b, ratios_b = pca_small(sample, dimensions, "svd")
    assert np.allclose(mean_a, mean_b) and np.allclose(var_a, var_b)
    assert np.allclose(axes_a @ axes_a.T, axes_b @ axes_b.T)
    assert np.allclose(ratios_a, ratios_b)
    new = np.array([[2.0, 3.0]])
    rec_a = pca_reconstruction(pca_coordinates(new, mean_a, axes_a), mean_a, axes_a)
    rec_b = pca_reconstruction(pca_coordinates(new, mean_b, axes_b), mean_b, axes_b)
    assert np.allclose(rec_a, rec_b)

shifted = np.array([[4., 7.], [2., 7.], [3., 8.], [3., 6.]])
shifted[:, 0] = 3 + 2 * (shifted[:, 0] - 3)
mean, axes, variances, ratios = pca_small(shifted, 1, "svd")
assert np.allclose(mean, [3, 7])
assert np.allclose(ratios, [0.8])
new_point = np.array([[10., 20.]])
assert np.allclose(pca_reconstruction(pca_coordinates(new_point, mean, axes), mean, axes), [[10., 7.]])
assert np.array_equal(pca_small(np.ones((3, 2)), 2, "covariance")[3], [0., 0.])
```

## Interview questions with model answers

**"Why does k-means converge, and to what?"** Each step minimizes the objective over one block of variables, so the objective never increases; there are finitely many partitions, so it terminates, at a local minimum that depends on initialization. Use k-means++ and several restarts.

**"When does k-means fail?"** Non-convex or nested clusters, clusters of very different size or density, outliers, unscaled features, and high dimensions where distances concentrate. GMMs handle elliptical clusters, DBSCAN and spectral clustering handle arbitrary shapes.

**"Derive EM and show it increases the likelihood."** Lower-bound the log-likelihood by Jensen with any distribution over the latents; the gap is the KL divergence to the posterior. The E-step sets that distribution to the posterior, closing the gap; the M-step maximizes the bound; hence the likelihood cannot decrease.

**"Why can a GMM's likelihood go to infinity?"** A component can centre on one point with vanishing covariance, giving that point infinite density while other components keep the rest of the likelihood finite. Regularize covariances or use a prior.

**"Show that maximizing projected variance and minimizing reconstruction error give the same PCA."** The squared norm of each point splits into projected and residual parts by Pythagoras, so maximizing one is minimizing the other; both are solved by the top eigenvectors of the covariance.

**"How do you read a t-SNE plot?"** Local neighbourhoods are meaningful; distances between clusters, cluster sizes, and densities are not, and the picture changes with perplexity and seed.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Unsupervised learning questions are a staple of breadth rounds; the hard versions ask for the derivation behind an algorithm or for the reason it fails on a particular dataset.

**Q1 (math). "Derive the EM updates for a Gaussian mixture."** The model is $p(x)=\sum_k\pi_k\mathcal{N}(x;\mu_k,\Sigma_k)$. In the E-step, compute the responsibilities

```math
r_{ik}=\frac{\pi_k\mathcal{N}(x_i;\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal{N}(x_i;\mu_j,\Sigma_j)},
```

the posterior probability that point $i$ came from component $k$. In the M-step, maximize the expected complete-data log-likelihood $\sum_i\sum_kr_{ik}[\log\pi_k+\log\mathcal{N}(x_i;\mu_k,\Sigma_k)]$. With $N_k=\sum_ir_{ik}$, setting derivatives to zero (with a Lagrange multiplier for $\sum_k\pi_k=1$) gives $\pi_k=N_k/n$, $\mu_k=\sum_ir_{ik}x_i/N_k$, and $\Sigma_k=\sum_ir_{ik}(x_i-\mu_k)(x_i-\mu_k)^\top/N_k$: weighted versions of the usual estimates. Each iteration does not decrease the log-likelihood, because EM maximizes a lower bound that touches the likelihood at the current parameters (Chapter 10's derivation). Practical details that interviewers probe are computing responsibilities in log space with log-sum-exp, adding a small multiple of the identity to each covariance to prevent collapse (Q3), and running from several initializations, since EM finds only a local maximum.

**Q2 (math). "Show that k-means is a limiting case of EM for Gaussian mixtures."** Take a mixture with equal weights and shared isotropic covariance $\sigma^2I$. The responsibilities are $r_{ik}\propto\exp(-\Vert x_i-\mu_k\Vert^2/(2\sigma^2))$. As $\sigma\to0$, the term for the nearest centre dominates all others exponentially, so $r_{ik}\to1$ for the nearest centre and $0$ otherwise: the E-step becomes hard assignment. The M-step for the means becomes the average of the assigned points. These are exactly the two steps of Lloyd's algorithm. The limit explains k-means' implicit assumptions: spherical clusters of similar size and spread, separated by the perpendicular bisectors between centres. It also explains its failure modes, such as elongated clusters, clusters of very different variance or size, and non-convex shapes, which a full-covariance mixture or a density-based method handles better.

**Q3 (depth). "Why can the likelihood of a Gaussian mixture be unbounded, and what do you do about it?"** Place one component's mean exactly on a data point and shrink its variance. That point's density under the component grows like $1/\sigma^d$ without bound, while the other points are explained by the remaining components, so the total likelihood tends to infinity. The maximum-likelihood estimate is therefore degenerate, and EM can drift towards such a singularity, especially with few points per component or in high dimensions. Remedies are a floor on variances or a ridge added to covariances; a prior on covariances (an inverse-Wishart prior gives MAP estimates that are always non-degenerate); tied or diagonal covariances; and restarting components that collapse. The phenomenon is the reason "maximize the likelihood" is not by itself a complete specification for mixture models.

**Q4 (depth). "How do you choose the number of clusters?"** No method is definitive, because "the number of clusters" depends on the scale of interest. The elbow method looks for a kink in the within-cluster sum of squares versus $k$, which always decreases. The silhouette score compares each point's mean distance to its own cluster with the mean distance to the nearest other cluster, and peaks for well-separated clusters. For probabilistic models, BIC $=-2\log\hat L+p\log n$ penalizes the number of parameters $p$ and is consistent for the number of mixture components under regularity conditions that mixtures only partially satisfy. The gap statistic compares the within-cluster dispersion with that of reference data without cluster structure. Stability analysis checks whether clusters are reproduced on subsamples. A strong answer adds that the downstream use should decide: clusters for customer segmentation must be actionable and stable, while clusters as features for a model can be chosen by validation performance.

**Q5 (breadth). "What does k-means++ do, and why does initialization matter?"** Lloyd's algorithm converges to a local minimum of the within-cluster sum of squares, and a bad start, such as two initial centres in one true cluster, can leave the solution poor. k-means++ chooses the first centre uniformly at random and each subsequent centre with probability proportional to $D(x)^2$, the squared distance to the nearest already chosen centre, so new centres tend to be far from existing ones. Arthur and Vassilvitskii proved that the expected cost of the initialization alone is within a factor $O(\log k)$ of the optimum. In practice one also runs several initializations and keeps the best objective. For very large datasets, scalable k-means++ (often written k-means-parallel, a variant that oversamples centres in a few rounds) and mini-batch k-means are used.

**Q6 (math). "How many eigenvalues of a sample covariance matrix would you expect to be large if the data were pure noise?"** For $n$ samples of $d$ independent unit-variance features with $d/n=\gamma$ fixed as both grow, the eigenvalues of the sample covariance do not concentrate at $1$; they spread over the Marchenko–Pastur interval $[(1-\sqrt\gamma)^2,(1+\sqrt\gamma)^2]$. With $n=1000$ and $d=500$, $\gamma=0.5$ and pure noise produces eigenvalues up to about $(1+\sqrt{0.5})^2\approx2.91$. A principal component whose eigenvalue is below this edge is indistinguishable from noise, so the "explained variance" of the top components of high-dimensional data must be compared with this baseline, not with $1$. In the spiked covariance model, a true signal eigenvalue $\ell$ is detectable only if $\ell>1+\sqrt\gamma$ (the BBP phase transition), and the corresponding sample eigenvector is only partially aligned with the true direction. These results matter for interpreting PCA on genomics data, on financial returns (where covariance cleaning by clipping the bulk is standard), and on neural-network weight matrices.

**Q7 (depth). "A linear autoencoder with a $k$-dimensional bottleneck is trained with squared error. What does it learn?"** At the global optimum, the composition of encoder and decoder is the orthogonal projection onto the top-$`k`$ principal subspace of the centred data, by the Eckart–Young theorem: the best rank-$`k`$ approximation in Frobenius norm is the truncated SVD. The encoder and decoder individually are determined only up to an invertible $k\times k$ transformation, $W_{\text{dec}}A^{-1}$ and $AW_{\text{enc}}$, so the learned features span the principal subspace but are generally not the principal directions themselves, and they are not orthogonal unless further constrained (weight decay favours a balanced, near-orthogonal factorization). Baldi and Hornik showed that this optimization problem has no spurious local minima, only saddles. Nonlinear autoencoders can represent curved manifolds, but with linear activations and squared loss the extra depth adds nothing.

**Q8 (breadth). "What can and cannot be read from a t-SNE or UMAP plot?"** Both methods preserve local neighbourhoods. t-SNE matches neighbour probabilities defined by Gaussian kernels in the input space, with bandwidths set by the perplexity, to Student-t neighbour probabilities in two dimensions, whose heavy tails let dissimilar points move far apart. As a result, which points are near each other is meaningful, but the sizes of clusters and the distances between clusters are not: t-SNE expands dense clusters and contracts sparse ones, and moderately separated groups can appear arbitrarily far apart. Results depend on perplexity, initialization, and random seed, so several runs should be compared. Random noise can show apparent structure at small perplexity. UMAP preserves somewhat more global structure and is faster, but the same caveats apply. Neither should be used to choose the number of clusters or as input features without validation. PCA is the honest first look, because its axes and distances have a definite meaning.

**Q9 (math). "Why does spectral clustering work? What is special about the zero eigenvalues of the graph Laplacian?"** Build a similarity graph with weights $W_{ij}$ and degrees $D_{ii}=\sum_jW_{ij}$, and form the Laplacian $L=D-W$. For any vector $f$, $f^\top Lf=\tfrac12\sum_{ij}W_{ij}(f_i-f_j)^2\ge0$, so $L$ is positive semidefinite, and $f^\top Lf=0$ exactly when $f$ is constant on every connected component. The multiplicity of the eigenvalue zero therefore equals the number of connected components, and the corresponding eigenvectors are indicator vectors of the components. When clusters are not perfectly disconnected but weakly connected, the bottom eigenvectors are perturbations of those indicators, so running k-means on the rows of the matrix of the first $k$ eigenvectors recovers the clusters. Minimizing $f^\top Lf$ subject to normalization is a relaxation of the (NP-hard) normalized-cut problem. Spectral clustering handles non-convex shapes that defeat k-means, at the cost of building a graph and computing eigenvectors.

**Q10 (breadth). "Compare DBSCAN, hierarchical clustering, and k-means."** DBSCAN grows clusters from core points that have at least `min_samples` neighbours within radius $\varepsilon$; it finds clusters of arbitrary shape, needs no number of clusters, and labels low-density points as noise, but it struggles when clusters have different densities, since one $\varepsilon$ fits all (HDBSCAN addresses this by considering all radii). Agglomerative hierarchical clustering merges the closest clusters step by step and gives a dendrogram that can be cut at any level; its behaviour depends on the linkage: single linkage follows chains and can merge distinct clusters through a thin bridge of points, complete linkage favours compact clusters, and Ward's linkage minimizes the increase in within-cluster variance and behaves like k-means. Naive agglomerative clustering costs $O(n^2)$ memory, which limits it to tens of thousands of points. k-means is fast and scales to millions but assumes convex, similar-sized clusters (Q2).

**Q11 (math). "Why can ICA separate mixed sources when PCA cannot, and why must the sources be non-Gaussian?"** ICA models $x=As$ with independent sources $s$ and an unknown mixing matrix $A$. PCA finds uncorrelated directions, which determines the sources only up to an arbitrary rotation: after whitening, any rotation $R$ of the whitened sources is still uncorrelated with unit variance. ICA resolves the rotation by requiring statistical independence, which is stronger than uncorrelatedness, and finds it by maximizing non-Gaussianity of the projections (kurtosis or negentropy), justified by the central limit theorem: mixtures of independent variables are closer to Gaussian than the sources. If the sources are Gaussian, the rotation cannot be resolved, because a rotation of independent standard Gaussians is again a vector of independent standard Gaussians, so the model is not identifiable (at most one source may be Gaussian). ICA recovers sources up to permutation and scaling, which suffices for problems such as separating EEG artefacts or mixed audio signals.

**Q12 (stats). "How do you evaluate a clustering when ground-truth labels exist? Why not use accuracy?"** Cluster labels are arbitrary, so accuracy requires first matching clusters to classes (Hungarian algorithm). Purity, the fraction of points in the majority class of their cluster, is trivially maximized by putting each point in its own cluster. The adjusted Rand index counts pairs of points on which the two partitions agree, corrected so that random labelings score about $0$ and identical partitions score $1$; normalized mutual information measures shared information between the two labelings. Both are invariant to label permutations and comparable across numbers of clusters, which is why they are standard. Without labels, internal measures such as the silhouette or the Davies–Bouldin index evaluate compactness and separation, but they favour the cluster shapes that their own geometry assumes, so they can disagree with the structure that matters for the application.

**Q13 (breadth). "What is a self-organizing map and how does it differ from k-means?"** A SOM is a set of prototypes arranged on a fixed grid. Each input moves its best-matching prototype and, with a weight that decays with grid distance, that prototype's grid neighbours towards it; the neighbourhood shrinks during training. With zero neighbourhood width it is k-means. The neighbourhood makes grid neighbours represent nearby regions of the data, so the map is an ordered, low-dimensional picture of the data, read through a U-matrix or component planes. It costs a little quantisation error, has no global energy function in its original form, and distorts density (prototype density grows like $p^{2/3}$ in one dimension), so it is a visualisation and exploration tool rather than a density model.

```python
# Checks for the interview answers of this section.
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import FastICA
from sklearn.datasets import make_moons
rng = np.random.default_rng(0)

# Q1: one hand-written EM step matches sklearn's update from the same initialization.
X = np.vstack([rng.normal(-2, 0.7, (200, 2)), rng.normal(2, 1.0, (300, 2))])
pi = np.array([0.5, 0.5]); mu = np.array([[-1.0, 0.0], [1.0, 0.0]]); Sig = np.array([np.eye(2), np.eye(2)])
def logN(X, m, S):
    d = X - m; Si = np.linalg.inv(S); return -0.5 * np.einsum('ni,ij,nj->n', d, Si, d) - 0.5 * np.log(np.linalg.det(2 * np.pi * S))
lr = np.stack([np.log(pi[k]) + logN(X, mu[k], Sig[k]) for k in range(2)], 1); r = np.exp(lr - lr.max(1, keepdims=True)); r /= r.sum(1, keepdims=True)
Nk = r.sum(0); mu1 = (r.T @ X) / Nk[:, None]
gm = GaussianMixture(2, covariance_type='full', max_iter=1, init_params='random', means_init=mu, weights_init=pi, precisions_init=np.array([np.eye(2)] * 2), reg_covar=0).fit(X)
print("Q1 manual vs sklearn means after one EM step:", np.abs(np.sort(mu1, 0) - np.sort(gm.means_, 0)).max())

# Q2: responsibilities harden as sigma -> 0.
c = np.array([[0.0], [1.0]]); x = np.array([0.4])
for s in (1.0, 0.3, 0.1, 0.03):
    w = np.exp(-((x - c[:, 0]) ** 2) / (2 * s ** 2)); print(f"Q2 sigma={s}: responsibilities {np.round(w / w.sum(), 4)}")

# Q3: likelihood of a 2-component GMM grows without bound as one variance shrinks on a data point.
data = rng.standard_normal(50)
for s in (1e-3, 1e-10, 1e-100):
    l1 = np.log(0.5) - (data - data[0]) ** 2 / (2 * s ** 2) - np.log(np.sqrt(2 * np.pi) * s)   # component on data[0]
    l2 = np.log(0.5) - data ** 2 / 2 - np.log(np.sqrt(2 * np.pi))                               # broad component
    print(f"Q3 sigma={s:g}: log-likelihood {np.logaddexp(l1, l2).sum():.1f}")

# Q6: Marchenko-Pastur edge for pure noise.
Z = rng.standard_normal((1000, 500)); ev = np.linalg.eigvalsh(Z.T @ Z / 1000)
print("Q6 largest noise eigenvalue:", round(ev.max(), 3), " MP edge:", round((1 + np.sqrt(0.5)) ** 2, 3), " smallest:", round(ev.min(), 3), " lower edge:", round((1 - np.sqrt(0.5)) ** 2, 3))

# Q7: linear autoencoder converges to the top-k principal subspace.
import torch
torch.manual_seed(0); A = torch.randn(6, 6); D = (torch.randn(2000, 6) * torch.tensor([3, 2, 1, 0.5, 0.2, 0.1])) @ A.T; D = D - D.mean(0)
enc = torch.nn.Linear(6, 2, bias=False); dec = torch.nn.Linear(2, 6, bias=False); opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-2)
for _ in range(4000): opt.zero_grad(); ((dec(enc(D)) - D) ** 2).mean().backward(); opt.step()
U = torch.linalg.svd(D, full_matrices=False).Vh[:2].T; Wd = dec.weight.detach(); Pd = Wd @ torch.linalg.pinv(Wd)
print("Q7 distance between learned and PCA projections:", round((Pd - U @ U.T).norm().item(), 4), " cosine of learned columns:", round((torch.nn.functional.normalize(Wd[:, 0], dim=0) @ torch.nn.functional.normalize(Wd[:, 1], dim=0)).item(), 3))

# Q9: zero eigenvalues of the Laplacian = number of connected components.
Wg = np.zeros((9, 9))
for comp in ([0, 1, 2], [3, 4, 5, 6], [7, 8]):
    for i in comp:
        for j in comp:
            if i != j: Wg[i, j] = 1
Lg = np.diag(Wg.sum(1)) - Wg; print("Q9 eigenvalues near zero:", int(np.sum(np.linalg.eigvalsh(Lg) < 1e-10)))
Xm, ym = make_moons(500, noise=0.05, random_state=0)
print("Q9 ARI on moons, k-means vs spectral:", round(adjusted_rand_score(ym, KMeans(2, n_init=10, random_state=0).fit_predict(Xm)), 3),
      round(adjusted_rand_score(ym, SpectralClustering(2, affinity='nearest_neighbors', random_state=0).fit_predict(Xm)), 3))

# Q11: ICA recovers non-Gaussian sources; Gaussian sources are not identifiable.
t = np.linspace(0, 8, 4000); S = np.column_stack([np.sign(np.sin(3 * t)), rng.uniform(-1, 1, t.size)]); Am = np.array([[1.0, 0.6], [0.4, 1.0]])
Sh = FastICA(2, random_state=0, whiten='unit-variance').fit_transform(S @ Am.T)
corr = np.abs(np.corrcoef(np.column_stack([S, Sh]).T)[:2, 2:]); print("Q11 |corr(true, recovered)|, best match per source:", np.round(corr.max(1), 4))
G = rng.standard_normal((4000, 2)); th = 0.7; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
print("Q11 rotated Gaussians still have identity covariance:", np.round(np.cov((G @ R.T).T), 2).tolist())

# Q12: ARI of a random labeling is ~0, and of all-singleton clusters (purity 1) is 0.
yt = rng.integers(0, 3, 600); print("Q12 ARI random:", round(adjusted_rand_score(yt, rng.integers(0, 3, 600)), 4), " ARI singletons:", round(adjusted_rand_score(yt, np.arange(600)), 4))
```

## Exercises

**Exercise 10.1.** Show that $\sum_i\Vert x_i-\mu\Vert^2=\sum_i\Vert x_i-\bar x\Vert^2+N\Vert\bar x-\mu\Vert^2$, and use it to explain why the centroid must be the mean.

*Solution.* Expand $x_i-\mu=(x_i-\bar x)+(\bar x-\mu)$; the cross term sums to zero because $\sum_i(x_i-\bar x)=0$. The second term is the only one depending on $\mu$, minimized at $\mu=\bar x$.

**Exercise 10.2.** Derive the E-step responsibilities for a two-component one-dimensional GMM with $\pi=(0.5,0.5)$, $\mu=(0,4)$, $\sigma=(1,1)$ at $x=1$.

*Solution.* The ratio of densities is $e^{-1/2}/e^{-9/2}=e^4\approx54.6$, so $r_1=54.6/55.6\approx0.982$ and $r_2\approx0.018$.

**Exercise 10.3.** The eigenvalues of a covariance matrix are 10, 5, 1, 0.5, 0.3, 0.2. How many components are needed to explain 90% of the variance, and what is the reconstruction error per point with that many?

*Solution.* Total 17. Cumulative: 10 (58.8%), 15 (88.2%), 16 (94.1%). Three components; the error is $0.5+0.3+0.2=1.0$.

**Exercise 10.4.** Why can ICA not separate independent Gaussian sources?

*Solution.* After whitening, independent standard Gaussians are rotation invariant: $Rs$ has the same distribution for every rotation $R$, so no statistic can distinguish the true unmixing from any rotation of it.

**Exercise 10.5.** Show that the graph Laplacian is PSD and that the indicator of a connected component is in its null space.

*Solution.* $f^\top Lf=\frac12\sum_{ij}W_{ij}(f_i-f_j)^2\ge0$. If $f$ is constant on a component and zero elsewhere, every term with $W_{ij}>0$ has $f_i=f_j$, because edges never cross components, so $Lf=0$.

**Exercise 10.6.** How many dimensions does the Johnson-Lindenstrauss lemma require to preserve all pairwise distances among $10^6$ points within 10%?

*Solution.* With the constant from the bound above, $k\approx\frac{4\ln N}{\epsilon^2/2-\epsilon^3/3}$; for $\epsilon=0.1$ and $N=10^6$, $k\approx4\cdot13.8/0.00467\approx11{,}800$, independent of the original dimension. Practical projections often use far fewer, accepting larger worst-case distortion.

**Exercise 10.7.** Show that the batch SOM update with neighbourhood $h_{cj}=\mathbb 1[c=j]$ is one iteration of Lloyd's algorithm, and that with a fixed neighbourhood the update $w_j=\sum_ih_{c(x_i),j}x_i/\sum_ih_{c(x_i),j}$ minimises $E=\sum_i\sum_jh_{c(x_i),j}\lVert x_i-w_j\rVert^2$ for fixed assignments.

*Solution.* With $h_{cj}=\mathbb 1[c=j]$, $w_j$ becomes the mean of the points whose nearest prototype is $j$, which is Lloyd's update. For fixed assignments $c(x_i)$, $E$ is a sum of convex quadratics in each $w_j$ separately; setting $\partial E/\partial w_j=-2\sum_ih_{c(x_i),j}(x_i-w_j)=0$ gives the weighted mean. The assignment step, however, minimises $\lVert x-w_c\rVert$ rather than $\sum_jh_{cj}\lVert x-w_j\rVert^2$, so the two steps do not jointly descend $E$; Heskes' modification uses the second criterion for the assignment, after which both steps decrease $E$ and the algorithm converges like k-means.

## Fundamentals and follow-up

### Centroid updates

**Fundamentals.** Points 1, 2 and 6 have been assigned to one cluster. What center minimizes the sum of their squared distances?

**Follow-up.** For real points $x_1,\ldots,x_n$ and positive weights $w_1,\ldots,w_n$, prove that the weighted mean minimizes $\sum_{i=1}^n w_i(x_i-c)^2$ over the center $c$.

### Worked solutions

**Fundamentals.** The center is $(1+2+6)/3=3$. At that value, the positive and negative signed displacements sum to zero.

**Follow-up.** Write $x_i-c=(x_i-\mu)+(\mu-c)$, where $\mu=\sum_i w_ix_i/\sum_i w_i$. In the expanded sum the cross term vanishes because $\sum_i w_i(x_i-\mu)=0$. The remaining term that depends on $c$ is $(\mu-c)^2\sum_i w_i$, which is nonnegative and zero only at $c=\mu$.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS229 (2026)](source:C01). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Self-organizing maps: Kohonen, "Self-organized formation of topologically correct feature maps" (Biological Cybernetics 1982) and *Self-Organizing Maps* (3rd edition, Springer 2001); Ritter and Schulten, "On the stationary state of Kohonen's self-organizing sensory mapping" (Biological Cybernetics 1986) for the magnification exponent; Erwin, Obermayer and Schulten, "Self-organizing maps: ordering, convergence properties and energy functions" (Biological Cybernetics 1992); Heskes, "Energy functions for self-organizing maps" (in *Kohonen Maps*, Elsevier 1999); Martinetz and Schulten, "A 'neural-gas' network learns topologies" (1991); Bishop, Svensén and Williams, "GTM: the generative topographic mapping" (Neural Computation 1998).

The CS229 notes on k-means ([S07](source:S07)), mixtures of Gaussians and EM ([S08](source:S08), [S09](source:S09)), factor analysis ([S10](source:S10)), PCA ([S11](source:S11)), and ICA ([S12](source:S12)), and MIT 6.867 lectures 15 to 18 on mixtures, EM, clustering, and spectral clustering ([M15](source:M15), [M16](source:M16), [M17](source:M17), [M18](source:M18)) cover this chapter in course form. The MIT 18.409 chapter on Gaussian mixture models ([B20](source:B20)) treats provable learning of mixtures, and the MIT 18.650 slides ([B16](source:B16)) include PCA. Von Luxburg, "A tutorial on spectral clustering" (Statistics and Computing, 2007), and Wattenberg, Viégas, and Johnson, "How to use t-SNE effectively" (Distill, 2016), are recommended reading. Dempster, Laird, and Rubin (1977) introduced EM; Neal and Hinton (1998) gave the free-energy view used here.
